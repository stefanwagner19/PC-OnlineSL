#[pyclass(module = "rupccl._core", name = "RustVTree")]
#[derive(Clone, Debug, Serialize, Deserialize)]
struct RustVTree {
    root: i64,
    nodes: BTreeMap<i64, VTreeNode>,
    next_node_id: i64,
}

#[pymethods]
impl RustVTree {
    #[staticmethod]
    fn random_vtree(py: Python<'_>, n_vars: usize) -> PyResult<Self> {
        Self::random_impl(py, n_vars)
    }

    #[staticmethod]
    fn random_balanced_vtree(py: Python<'_>, n_vars: usize) -> PyResult<Self> {
        if n_vars == 0 {
            return Err(PyValueError::new_err("n_vars must be >= 1"));
        }

        let random_mod = py.import_bound("random")?;
        let available_vars: Vec<i64> = (0..(n_vars as i64)).collect();
        let py_list = PyList::new_bound(py, &available_vars);
        random_mod.call_method1("shuffle", (py_list.clone(),))?;
        let shuffled: Vec<i64> = py_list.extract()?;

        let mut tree = Self {
            root: -1,
            nodes: BTreeMap::new(),
            next_node_id: 1,
        };

        let root = tree.build_balanced_tree(&shuffled)?;
        tree.root = root;
        Ok(tree)
    }

    #[staticmethod]
    fn from_json(json: &str) -> PyResult<Self> {
        serde_json::from_str(json)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to deserialize VTree: {e}")))
    }
}

impl RustVTree {
    fn random_impl(py: Python<'_>, n_vars: usize) -> PyResult<Self> {
        if n_vars == 0 {
            return Err(PyValueError::new_err("n_vars must be >= 1"));
        }

        let random_mod = py.import_bound("random")?;
        let available_vars: Vec<i64> = (0..(n_vars as i64)).collect();
        let py_list = PyList::new_bound(py, &available_vars);
        random_mod.call_method1("shuffle", (py_list.clone(),))?;
        let shuffled: Vec<i64> = py_list.extract()?;

        let mut tree = Self {
            root: -1,
            nodes: BTreeMap::new(),
            next_node_id: 1,
        };

        let root = tree.build_tree(&random_mod, &shuffled)?;
        tree.root = root;
        Ok(tree)
    }

    fn next_id(&mut self) -> i64 {
        let out = self.next_node_id;
        self.next_node_id += 1;
        out
    }

    fn add_outer(&mut self, var: i64) -> i64 {
        let id = self.next_id();
        self.nodes.insert(
            id,
            VTreeNode {
                id,
                kind: VTreeNodeKind::Outer { var },
            },
        );
        id
    }

    fn add_inner(&mut self, children: Vec<i64>) -> i64 {
        let id = self.next_id();
        self.nodes.insert(
            id,
            VTreeNode {
                id,
                kind: VTreeNodeKind::Inner { children },
            },
        );
        id
    }

    fn build_tree(
        &mut self,
        random_mod: &Bound<'_, PyModule>,
        variables: &[i64],
    ) -> PyResult<i64> {
        if variables.len() == 1 {
            Ok(self.add_outer(variables[0] + 1))
        } else {
            let split_point: usize = random_mod
                .call_method1("randint", (1, (variables.len() - 1) as i64))?
                .extract()?;
            let left = self.build_tree(
                random_mod,
                &variables[..split_point],
            )?;
            let right = self.build_tree(
                random_mod,
                &variables[split_point..],
            )?;
            Ok(self.add_inner(vec![left, right]))
        }
    }

    fn build_balanced_tree(&mut self, variables: &[i64]) -> PyResult<i64> {
        if variables.len() == 1 {
            Ok(self.add_outer(variables[0] + 1))
        } else {
            let split_point = variables.len() / 2;
            let left = self.build_balanced_tree(&variables[..split_point])?;
            let right = self.build_balanced_tree(&variables[split_point..])?;
            Ok(self.add_inner(vec![left, right]))
        }
    }
}
