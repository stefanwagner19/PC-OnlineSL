use indexmap::IndexMap;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyList, PyModule};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

include!("types.rs");
include!("vtree.rs");
include!("circuit.rs");
include!("cache.rs");
include!("graph.rs");
include!("forward.rs");
include!("update.rs");
include!("split.rs");
include!("merge.rs");
include!("mi.rs");
include!("input.rs");

pub(crate) fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustVTree>()?;
    m.add_class::<RustCircuitCore>()?;
    Ok(())
}
