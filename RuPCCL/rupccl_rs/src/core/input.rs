fn increment_dictionary(d: &mut HashMap<i64, f64>, key: i64, val: f64) {
    let e = d.entry(key).or_insert(0.0);
    *e += val;
}

#[derive(Debug)]
struct InputBatch {
    rows: usize,
    cols: usize,
    data_ptr: usize,
    _owned: Option<Vec<u8>>,
}

impl InputBatch {
    fn from_flat(rows: usize, cols: usize, flat: Vec<u8>) -> PyResult<Self> {
        if rows * cols != flat.len() {
            return Err(PyValueError::new_err(format!(
                "Invalid input matrix shape: rows={rows} cols={cols} flat_len={}",
                flat.len()
            )));
        }
        let data_ptr = flat.as_ptr() as usize;
        Ok(Self {
            rows,
            cols,
            data_ptr,
            _owned: Some(flat),
        })
    }

    fn from_borrowed_contiguous(rows: usize, cols: usize, data_ptr: usize) -> Self {
        Self {
            rows,
            cols,
            data_ptr,
            _owned: None,
        }
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.data_ptr as *const u8
    }

}

fn extract_input_batch(x: &Bound<'_, PyAny>) -> PyResult<InputBatch> {
    if let Ok(arr) = x.extract::<PyReadonlyArray2<bool>>() {
        let view = arr.as_array();
        let rows = view.shape()[0];
        let cols = view.shape()[1];
        if view.is_standard_layout() {
            return Ok(InputBatch::from_borrowed_contiguous(
                rows,
                cols,
                view.as_ptr() as *const u8 as usize,
            ));
        }
        let flat: Vec<u8> = view.iter().map(|&z| if z { 1 } else { 0 }).collect();
        return InputBatch::from_flat(rows, cols, flat);
    }

    if let Ok(arr) = x.extract::<PyReadonlyArray2<i8>>() {
        let view = arr.as_array();
        let rows = view.shape()[0];
        let cols = view.shape()[1];
        if view.is_standard_layout() {
            return Ok(InputBatch::from_borrowed_contiguous(
                rows,
                cols,
                view.as_ptr() as *const u8 as usize,
            ));
        }
        let flat: Vec<u8> = view.iter().map(|&z| if z != 0 { 1 } else { 0 }).collect();
        return InputBatch::from_flat(rows, cols, flat);
    }

    if let Ok(arr) = x.extract::<PyReadonlyArray1<bool>>() {
        let view = arr.as_array();
        let cols = view.len();
        if view.is_standard_layout() {
            return Ok(InputBatch::from_borrowed_contiguous(
                1,
                cols,
                view.as_ptr() as *const u8 as usize,
            ));
        }
        let flat: Vec<u8> = view.iter().map(|&z| if z { 1 } else { 0 }).collect();
        return InputBatch::from_flat(1, cols, flat);
    }

    if let Ok(arr) = x.extract::<PyReadonlyArray1<i8>>() {
        let view = arr.as_array();
        let cols = view.len();
        if view.is_standard_layout() {
            return Ok(InputBatch::from_borrowed_contiguous(
                1,
                cols,
                view.as_ptr() as *const u8 as usize,
            ));
        }
        let flat: Vec<u8> = view.iter().map(|&z| if z != 0 { 1 } else { 0 }).collect();
        return InputBatch::from_flat(1, cols, flat);
    }

    if let Ok(v) = x.extract::<Vec<Vec<bool>>>() {
        if v.is_empty() {
            return InputBatch::from_flat(0, 0, Vec::new());
        }
        let rows = v.len();
        let cols = v[0].len();
        if v.iter().any(|row| row.len() != cols) {
            return Err(PyValueError::new_err(
                "Nested bool list rows must have equal length",
            ));
        }
        let flat: Vec<u8> = v
            .into_iter()
            .flat_map(|row| row.into_iter().map(|z| if z { 1 } else { 0 }))
            .collect();
        return InputBatch::from_flat(rows, cols, flat);
    }

    if let Ok(v) = x.extract::<Vec<Vec<i8>>>() {
        if v.is_empty() {
            return InputBatch::from_flat(0, 0, Vec::new());
        }
        let rows = v.len();
        let cols = v[0].len();
        if v.iter().any(|row| row.len() != cols) {
            return Err(PyValueError::new_err(
                "Nested int8 list rows must have equal length",
            ));
        }
        let flat: Vec<u8> = v
            .into_iter()
            .flat_map(|row| row.into_iter().map(|z| if z != 0 { 1 } else { 0 }))
            .collect();
        return InputBatch::from_flat(rows, cols, flat);
    }

    Err(PyTypeError::new_err(
        "Expected a 1D/2D numpy bool/int8 array or nested bool/int8 list",
    ))
}
