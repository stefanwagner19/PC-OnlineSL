use pyo3::prelude::*;

mod core;

#[pymodule]
fn _core(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    core::register_module(m)
}
