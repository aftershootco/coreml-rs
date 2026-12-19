use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_core_ml::{
    MLAllComputeDevices, MLCPUComputeDevice, MLComputeDeviceProtocol, MLComputePlan,
    MLGPUComputeDevice, MLModel, MLModelConfiguration, MLModelStructure,
    MLNeuralEngineComputeDevice,
};
use objc2_foundation::{NSArray, NSError};

use crate::error::NativeCoreMLError;
use crate::sys::availability::{macos_14, macos_14_4, with_pool};
use crate::sys::error::{description_of, error_from_nserror};
use crate::sys::url::path_to_file_url;

/// Classification of a Core ML compute device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeDeviceKind {
    Cpu,
    Gpu { name: String },
    NeuralEngine { total_core_count: usize },
    Unknown(String),
}

/// Runtime description of a Core ML compute device (macOS 14+).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeDeviceInfo {
    pub kind: ComputeDeviceKind,
    pub description: String,
}

/// Compact summary of an `MLModelStructure` (macOS 14.4+).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelStructureSummary {
    NeuralNetwork {
        layer_count: usize,
        layers: Vec<(String, String)>,
    },
    Program {
        functions: BTreeMap<String, Vec<String>>,
    },
    Pipeline {
        sub_model_names: Vec<String>,
    },
    Unknown,
}

/// Summary of preferred compute device assignments from `MLComputePlan` (macOS 14.4+).
#[derive(Debug, Clone)]
pub struct ComputePlanSummary {
    pub structure: ModelStructureSummary,
    pub preferred_devices: BTreeMap<String, ComputeDeviceInfo>,
}

fn classify_device(device: &ProtocolObject<dyn MLComputeDeviceProtocol>) -> ComputeDeviceInfo {
    let obj: &AnyObject = device.as_ref();
    let description = description_of(obj);
    let kind = if obj.downcast_ref::<MLCPUComputeDevice>().is_some() {
        ComputeDeviceKind::Cpu
    } else if let Some(ane) = obj.downcast_ref::<MLNeuralEngineComputeDevice>() {
        let cores = unsafe { ane.totalCoreCount() }.max(0) as usize;
        ComputeDeviceKind::NeuralEngine {
            total_core_count: cores,
        }
    } else if obj.downcast_ref::<MLGPUComputeDevice>().is_some() {
        ComputeDeviceKind::Gpu {
            name: description.clone(),
        }
    } else {
        ComputeDeviceKind::Unknown(description.clone())
    };
    ComputeDeviceInfo { kind, description }
}

fn convert_device_array(
    devices: &NSArray<ProtocolObject<dyn MLComputeDeviceProtocol>>,
) -> Vec<ComputeDeviceInfo> {
    (0..devices.len())
        .map(|index| classify_device(&devices.objectAtIndex(index)))
        .collect()
}

/// Returns all Core ML compute devices reported by the OS (macOS 14+).
pub(crate) fn all_compute_devices() -> Result<Vec<ComputeDeviceInfo>, String> {
    if !macos_14() {
        return Err("MLAllComputeDevices requires macOS 14.0 or newer".to_string());
    }
    with_pool(|| {
        let devices = unsafe { MLAllComputeDevices() };
        Ok(convert_device_array(&devices))
    })
}

/// Returns compute devices available to a specific `MLModel` (macOS 14+).
pub(crate) fn available_compute_devices() -> Result<Vec<ComputeDeviceInfo>, String> {
    if !macos_14() {
        return Err("MLModel.availableComputeDevices requires macOS 14.0 or newer".to_string());
    }
    with_pool(|| {
        let devices = unsafe { MLModel::availableComputeDevices() };
        Ok(convert_device_array(&devices))
    })
}

fn summarize_structure(structure: &MLModelStructure) -> ModelStructureSummary {
    if let Some(nn) = unsafe { structure.neuralNetwork() } {
        let layers = unsafe { nn.layers() };
        let mut items = Vec::with_capacity(layers.len());
        for i in 0..layers.len() {
            let layer = layers.objectAtIndex(i);
            let name = unsafe { layer.name() }.to_string();
            let ty = unsafe { layer.r#type() }.to_string();
            items.push((name, ty));
        }
        ModelStructureSummary::NeuralNetwork {
            layer_count: items.len(),
            layers: items,
        }
    } else if let Some(program) = unsafe { structure.program() } {
        let funcs = unsafe { program.functions() };
        let (names, values) = funcs.to_vecs();
        let mut functions = BTreeMap::new();
        for (name, func) in names.iter().zip(values.iter()) {
            let block = unsafe { func.block() };
            let ops = unsafe { block.operations() };
            let op_names = (0..ops.len())
                .map(|i| unsafe { ops.objectAtIndex(i).operatorName() }.to_string())
                .collect();
            functions.insert(name.to_string(), op_names);
        }
        ModelStructureSummary::Program { functions }
    } else if let Some(pipeline) = unsafe { structure.pipeline() } {
        let names = unsafe { pipeline.subModelNames() };
        let sub_model_names = (0..names.len())
            .map(|i| names.objectAtIndex(i).to_string())
            .collect();
        ModelStructureSummary::Pipeline { sub_model_names }
    } else {
        ModelStructureSummary::Unknown
    }
}

/// Loads `MLModelStructure` for a compiled `.mlmodelc` directory (macOS 14.4+).
pub(crate) fn load_model_structure(
    compiled_path: &Path,
    timeout: Option<Duration>,
) -> Result<ModelStructureSummary, Box<NativeCoreMLError>> {
    if !macos_14_4() {
        return Err(Box::new(NativeCoreMLError::bridge(
            "MLModelStructure requires macOS 14.4 or newer",
        )));
    }
    struct SendSummary(ModelStructureSummary);
    unsafe impl Send for SendSummary {}

    with_pool(|| {
        let url = path_to_file_url(compiled_path, true)?;
        let state: AsyncSlot<SendSummary> = Arc::new((Mutex::new(None), Condvar::new()));
        let cb_state = Arc::clone(&state);
        let handler = RcBlock::new(move |structure: *mut MLModelStructure, error: *mut NSError| {
            let result = if let Some(error) = unsafe { error.as_ref() } {
                Err(Box::new(error_from_nserror(error)))
            } else if let Some(structure) = unsafe { Retained::retain(structure) } {
                Ok(SendSummary(summarize_structure(&structure)))
            } else {
                Err(Box::new(NativeCoreMLError::bridge(
                    "MLModelStructure returned neither a structure nor an error",
                )))
            };
            let (lock, cvar) = &*cb_state;
            if let Ok(mut guard) = lock.lock() {
                *guard = Some(result);
                cvar.notify_one();
            }
        });
        unsafe { MLModelStructure::loadContentsOfURL_completionHandler(&url, &handler) };
        wait_for_result(&state, timeout, "MLModelStructure load").map(|s| s.0)
    })
}

/// Loads `MLComputePlan` for a compiled `.mlmodelc` directory (macOS 14.4+).
pub(crate) fn load_compute_plan(
    compiled_path: &Path,
    config: &MLModelConfiguration,
    timeout: Option<Duration>,
) -> Result<ComputePlanSummary, Box<NativeCoreMLError>> {
    if !macos_14_4() {
        return Err(Box::new(NativeCoreMLError::bridge(
            "MLComputePlan requires macOS 14.4 or newer",
        )));
    }
    struct SendPlan(ComputePlanSummary);
    unsafe impl Send for SendPlan {}

    with_pool(|| {
        let url = path_to_file_url(compiled_path, true)?;
        let state: AsyncSlot<SendPlan> = Arc::new((Mutex::new(None), Condvar::new()));
        let cb_state = Arc::clone(&state);
        let handler = RcBlock::new(move |plan: *mut MLComputePlan, error: *mut NSError| {
            let result = if let Some(error) = unsafe { error.as_ref() } {
                Err(Box::new(error_from_nserror(error)))
            } else if let Some(plan) = unsafe { Retained::retain(plan) } {
                Ok(SendPlan(summarize_plan(&plan)))
            } else {
                Err(Box::new(NativeCoreMLError::bridge(
                    "MLComputePlan returned neither a plan nor an error",
                )))
            };
            let (lock, cvar) = &*cb_state;
            if let Ok(mut guard) = lock.lock() {
                *guard = Some(result);
                cvar.notify_one();
            }
        });
        unsafe {
            MLComputePlan::loadContentsOfURL_configuration_completionHandler(&url, config, &handler)
        };
        wait_for_result(&state, timeout, "MLComputePlan load").map(|p| p.0)
    })
}

fn summarize_plan(plan: &MLComputePlan) -> ComputePlanSummary {
    let raw_structure = unsafe { plan.modelStructure() };
    let structure = summarize_structure(&raw_structure);
    let mut preferred_devices = BTreeMap::new();
    if let Some(nn) = unsafe { raw_structure.neuralNetwork() } {
        let layers = unsafe { nn.layers() };
        for i in 0..layers.len() {
            let layer = layers.objectAtIndex(i);
            if let Some(usage) = unsafe { plan.computeDeviceUsageForNeuralNetworkLayer(&layer) } {
                let device = unsafe { usage.preferredComputeDevice() };
                preferred_devices.insert(
                    unsafe { layer.name() }.to_string(),
                    classify_device(&device),
                );
            }
        }
    } else if let Some(program) = unsafe { raw_structure.program() } {
        let funcs = unsafe { program.functions() };
        let (names, values) = funcs.to_vecs();
        for (func_name, func) in names.iter().zip(values.iter()) {
            let block = unsafe { func.block() };
            let ops = unsafe { block.operations() };
            for i in 0..ops.len() {
                let op = ops.objectAtIndex(i);
                if let Some(usage) = unsafe { plan.computeDeviceUsageForMLProgramOperation(&op) } {
                    let device = unsafe { usage.preferredComputeDevice() };
                    let key = format!(
                        "{func_name}:{i}:{}",
                        unsafe { op.operatorName() }
                    );
                    preferred_devices.insert(key, classify_device(&device));
                }
            }
        }
    }
    ComputePlanSummary {
        structure,
        preferred_devices,
    }
}

type AsyncSlot<T> = Arc<(Mutex<Option<Result<T, Box<NativeCoreMLError>>>>, Condvar)>;

fn wait_for_result<T>(
    state: &AsyncSlot<T>,
    timeout: Option<Duration>,
    label: &str,
) -> Result<T, Box<NativeCoreMLError>> {
    let (lock, cvar) = &**state;
    let mut guard = lock
        .lock()
        .map_err(|_| Box::new(NativeCoreMLError::bridge(&format!("{label} lock poisoned"))))?;
    match timeout {
        Some(limit) => {
            let deadline = Instant::now() + limit;
            loop {
                if let Some(res) = guard.take() {
                    return res;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(Box::new(NativeCoreMLError::bridge(&format!(
                        "{label} timed out after {limit:?}"
                    ))));
                }
                let (next_guard, wait_res) = cvar.wait_timeout(guard, remaining).map_err(|_| {
                    Box::new(NativeCoreMLError::bridge(&format!("{label} lock poisoned")))
                })?;
                guard = next_guard;
                if let Some(res) = guard.take() {
                    return res;
                }
                if wait_res.timed_out() {
                    return Err(Box::new(NativeCoreMLError::bridge(&format!(
                        "{label} timed out after {limit:?}"
                    ))));
                }
            }
        }
        None => loop {
            if let Some(res) = guard.take() {
                return res;
            }
            guard = cvar.wait(guard).map_err(|_| {
                Box::new(NativeCoreMLError::bridge(&format!("{label} lock poisoned")))
            })?;
        },
    }
}
