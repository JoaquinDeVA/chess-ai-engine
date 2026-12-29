//! Reading a network from the JSON file that the laboratory saves (`chess_lab.models.store`): its
//! `schema`, its `features` and its `layers`, with the weights rounded to `f32` as they are read.
//! The file also names the `activation`, the `perspective`, the `width` and the `output_buckets`,
//! which must agree with what this engine does and with the layers; the `name` and the `rep` the
//! laboratory trained it with are accepted and not used.

use std::path::{Component, Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;

use super::{Layer, Net, ACTIVATION, PERSPECTIVE};
use crate::eval::FEATURES;

/// Version of the file format that this reader knows, and the only one it reads: the same shapes
/// of another version could mean something else (other inputs, another activation) and would load
/// and play badly. Raise it with every change of meaning; the laboratory writes this number.
/// Version 4 is `pst_threats_kb8` with `screlu`.
pub const SCHEMA: u64 = 4;

/// The file name of a model inside its directory.
const MODEL_FILE: &str = "model.json";

/// The version alone, read first so that a file of another one is rejected whatever its shape.
#[derive(Deserialize)]
struct Header {
    schema: Option<Value>,
}

/// The rest of the file. What it declares about itself is kept untyped, to say what is wrong.
#[derive(Deserialize)]
struct File {
    schema: Option<Value>,
    features: Option<Value>,
    activation: Option<Value>,
    perspective: Option<Value>,
    width: Option<Value>,
    output_buckets: Option<Value>,
    name: Option<Value>,
    rep: Option<Value>,
    layers: Option<Vec<RawLayer>>,
}

#[derive(Deserialize)]
struct RawLayer {
    fan_in: Option<u64>,
    fan_out: Option<u64>,
    // `f64` and then `as f32`, so that rounding and overflow do not depend on the parser.
    weights: Option<Vec<f64>>,
    bias: Option<Vec<f64>>,
}

impl Net {
    /// A network from its JSON file: its `schema` and `features` and its `layers`, each with
    /// `fan_in`, `fan_out`, row-major `weights` and `bias`.
    pub fn from_json(text: &str) -> Result<Net, String> {
        let mut declared: File = match serde_json::from_str(text) {
            Ok(file) => file,
            Err(err) => {
                // Report schema mismatches before layer shape errors from an older format.
                if let Ok(header) = serde_json::from_str::<Header>(text) {
                    check_schema(header.schema.as_ref())?;
                }
                return Err(err.to_string());
            }
        };
        check_schema(declared.schema.as_ref())?;
        if declared.features.as_ref().and_then(Value::as_str) != Some(FEATURES) {
            return Err(format!("model: the features must be {FEATURES}"));
        }
        let numbers = |values: Option<Vec<f64>>| -> Result<Vec<f32>, String> {
            values
                .ok_or("model: no weights")?
                .into_iter()
                .map(|w| {
                    let w = w as f32;
                    if w.is_finite() {
                        Ok(w)
                    } else {
                        Err("model: weight is not finite".to_string())
                    }
                })
                .collect()
        };
        let layers = declared
            .layers
            .take()
            .ok_or("model: layers is not a list")?
            .into_iter()
            .map(|layer| {
                let size = |value: Option<u64>, key: &str| {
                    value
                        .map(|n| n as usize)
                        .ok_or(format!("model: layer has no {key}"))
                };
                Ok(Layer {
                    fan_in: size(layer.fan_in, "fan_in")?,
                    fan_out: size(layer.fan_out, "fan_out")?,
                    weights: numbers(layer.weights)?,
                    bias: numbers(layer.bias)?,
                })
            })
            .collect::<Result<Vec<Layer>, String>>()?;
        let Ok([accumulator, output]) = <[Layer; 2]>::try_from(layers) else {
            return Err("model: a network has an accumulator and an output layer".into());
        };
        check_declared(&declared, accumulator.fan_out, output.fan_out)?;
        Net::new(accumulator, output)
    }

    /// A network from `path`: a model file, or a directory with a `model.json` in it.
    pub fn from_path(path: &Path) -> Result<Net, String> {
        let file = if path.is_dir() {
            path.join(MODEL_FILE)
        } else {
            path.to_path_buf()
        };
        let text = std::fs::read_to_string(&file)
            .map_err(|e| format!("model: cannot read {}: {e}", file.display()))?;
        Net::from_json(&text).map_err(|e| format!("{e} ({})", file.display()))
    }
}

/// What a file says about itself must be what this engine does and what its layers
/// are.
fn check_schema(schema: Option<&Value>) -> Result<(), String> {
    match schema.and_then(Value::as_u64) {
        None => Err("model: the file has no schema".into()),
        Some(SCHEMA) => Ok(()),
        Some(schema) => Err(format!(
            "model: schema {schema} is not the {SCHEMA} this engine reads"
        )),
    }
}

fn check_declared(file: &File, width: usize, buckets: usize) -> Result<(), String> {
    let text = |value: &Option<Value>, key: &str, expected: &str| match value
        .as_ref()
        .and_then(Value::as_str)
    {
        Some(found) if found == expected => Ok(()),
        Some(found) => Err(format!(
            "model: the {key} is {found}, this engine reads {expected}"
        )),
        None => Err(format!(
            "model: the {key} is missing, this engine reads {expected}"
        )),
    };
    text(&file.activation, "activation", ACTIVATION)?;
    text(&file.perspective, "perspective", PERSPECTIVE)?;
    let number = |value: &Option<Value>, key: &str, layer: usize| match value
        .as_ref()
        .and_then(Value::as_u64)
    {
        Some(found) if found == layer as u64 => Ok(()),
        Some(found) => Err(format!(
            "model: the {key} is {found}, the layers have {layer}"
        )),
        None => Err(format!("model: the {key} is missing")),
    };
    number(&file.width, "width", width)?;
    number(&file.output_buckets, "output_buckets", buckets)?;
    if file.name.as_ref().is_some_and(|name| !name.is_string()) {
        return Err("model: the name is not a string".into());
    }
    if file.rep.as_ref().is_some_and(|rep| !rep.is_object()) {
        return Err("model: the rep is not an object".into());
    }
    Ok(())
}

/// The file of the model `spec`: a directory with a `model.json`, a file, or (with `models_dir`)
/// the name of a model in it, as a directory `<name>/model.json` or a file `<name>.json`.
pub fn resolve_model_path(spec: &str, models_dir: Option<&Path>) -> Result<PathBuf, String> {
    let path = Path::new(spec);
    if path.is_dir() {
        let file = path.join(MODEL_FILE);
        return if file.is_file() {
            Ok(file)
        } else {
            Err(format!("model: {spec} has no {MODEL_FILE}"))
        };
    }
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if let Some(dir) = models_dir {
        let is_a_name =
            !spec.is_empty() && path.components().all(|c| matches!(c, Component::Normal(_)));
        if is_a_name {
            let folder = dir.join(spec).join(MODEL_FILE);
            if folder.is_file() {
                return Ok(folder);
            }
            let file = dir.join(format!("{spec}.json"));
            if file.is_file() {
                return Ok(file);
            }
        }
    }
    Err(format!(
        "model: {spec} is not a model file, a model directory or a model name"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::INPUTS;

    /// The file of a network of sixteen units in the accumulator, with `rows` inputs and an output
    /// layer of `last_in` inputs and `units` units, with the given `schema` and the `extra` fields
    /// before the layers.
    fn net_json_of(schema: u64, extra: &str, rows: usize, last_in: usize, units: usize) -> String {
        let first = format!(
            r#"{{"fan_in":{rows},"fan_out":16,"weights":{:?},"bias":{:?}}}"#,
            vec![0.0; rows * 16],
            [0.5; 16]
        );
        let last = format!(
            r#"{{"fan_in":{last_in},"fan_out":{units},"weights":{:?},"bias":{:?}}}"#,
            vec![1.0; last_in * units],
            vec![0.0; units]
        );
        format!(r#"{{"schema":{schema},"features":"{FEATURES}",{extra}"layers":[{first},{last}]}}"#)
    }

    /// The fields that the file declares, consistent with a network of width 16 and one bucket.
    const DECLARED: &str = r#""name":"m","activation":"screlu","perspective":"both","width":16,"output_buckets":1,"rep":{"k":0.5},"#;

    /// The declared fields of a network of width 16 and `buckets` output units.
    fn declared(buckets: usize) -> String {
        DECLARED.replace(
            r#""output_buckets":1"#,
            &format!(r#""output_buckets":{buckets}"#),
        )
    }

    fn net_json(extra: &str, rows: usize, last_in: usize, units: usize) -> String {
        net_json_of(SCHEMA, &format!("{DECLARED}{extra}"), rows, last_in, units)
    }

    fn valid_net_json() -> &'static str {
        static JSON: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        JSON.get_or_init(|| net_json("", INPUTS, 32, 1))
    }

    fn loads(text: &str) -> bool {
        Net::from_json(text).is_ok()
    }

    fn error(text: &str) -> String {
        Net::from_json(text).err().expect("it must not load")
    }

    #[test]
    fn the_schema_is_required_and_exactly_the_reader_one() {
        assert!(loads(valid_net_json()));
        let stub = net_json("", 1, 32, 1);
        let field = format!(r#""schema":{SCHEMA},"#);
        assert!(error(&stub.replace(&field, "")).contains("no schema"));
        for other in [0, 1, 2, 3, SCHEMA + 1] {
            let broken = stub.replace(&field, &format!(r#""schema":{other},"#));
            assert!(error(&broken).contains("not the"), "schema {other}");
        }
        assert!(!loads(&stub.replace(&field, r#""schema":"4","#)));
    }

    #[test]
    fn the_file_declares_what_the_engine_reads() {
        let stub = net_json("", 1, 32, 1);
        for (from, to, word) in [
            (r#""activation":"screlu","#, "", "activation"),
            (
                r#""activation":"screlu""#,
                r#""activation":"crelu""#,
                "activation",
            ),
            (r#""perspective":"both","#, "", "perspective"),
            (
                r#""perspective":"both""#,
                r#""perspective":"mover""#,
                "perspective",
            ),
            (r#""width":16"#, r#""width":24"#, "width"),
            (r#""width":16,"#, "", "width"),
            (
                r#""output_buckets":1"#,
                r#""output_buckets":8"#,
                "output_buckets",
            ),
            (r#""output_buckets":1,"#, "", "output_buckets"),
            (r#""name":"m""#, r#""name":3"#, "name"),
            (r#""rep":{"k":0.5}"#, r#""rep":[]"#, "rep"),
        ] {
            let broken = stub.replace(from, to);
            assert_ne!(broken, stub, "{from}");
            let message = error(&broken);
            assert!(message.contains(word), "{from}: {message}");
        }
        // the name and the rep are optional
        let bare = valid_net_json()
            .replace(r#""name":"m","#, "")
            .replace(r#""rep":{"k":0.5},"#, "");
        assert!(loads(&bare));
    }

    #[test]
    fn only_the_features_of_the_engine_load() {
        let stub = net_json("", 1, 32, 1);
        assert!(!loads(&stub.replace(FEATURES, "pst_slotted")));
        assert!(!loads(&stub.replace(FEATURES, "pst_threats_kpz")));
        assert!(!loads(&stub.replace(FEATURES, "pst_threats")));
    }

    #[test]
    fn the_shapes_of_the_layers_are_checked() {
        let of = |rows, last_in, units| net_json_of(SCHEMA, &declared(units), rows, last_in, units);
        assert!(loads(&of(INPUTS, 32, 8)));
        assert!(!loads(&of(768, 32, 8)));
        assert!(!loads(&of(INPUTS, 16, 8)));
        assert!(!loads(&of(INPUTS, 32, 33)));
    }

    #[test]
    fn a_weight_that_is_not_finite_as_f32_is_rejected() {
        let stub = net_json("", 1, 32, 1);
        // 1e40 fits an f64 but rounds to infinity as f32
        let big = stub.replacen("0.0", "1e40", 1);
        assert!(error(&big).contains("not finite"));
        let nan = stub.replacen("0.0", "NaN", 1);
        assert!(!loads(&nan));
    }

    #[test]
    fn there_is_no_third_layer() {
        let stub = net_json("", 1, 32, 1);
        let head = r#"},{"fan_in":1,"fan_out":1,"weights":[1.0],"bias":[0.0]}]}"#;
        assert!(!loads(&stub.replacen("}]}", head, 1)));
    }

    #[test]
    fn the_net_reports_its_width_and_buckets() {
        let net = Net::from_json(valid_net_json()).unwrap();
        assert_eq!((net.width(), net.buckets()), (16, 1));
    }

    /// A directory of the tests, empty and new, removed at the end of the test.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Scratch {
            let dir =
                std::env::temp_dir().join(format!("chess_core_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_model_is_found_by_file_directory_or_name() {
        let scratch = Scratch::new("resolve");
        let root = &scratch.0;
        let json = valid_net_json();
        let file = root.join("alone.json");
        std::fs::write(&file, json).unwrap();
        let folder = root.join("folder");
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(folder.join("model.json"), json).unwrap();
        let empty = root.join("empty");
        std::fs::create_dir(&empty).unwrap();
        let models = root.join("models");
        std::fs::create_dir_all(models.join("named")).unwrap();
        std::fs::write(models.join("named").join("model.json"), json).unwrap();
        std::fs::write(models.join("flat.json"), json).unwrap();

        let by = |spec: &str, dir: Option<&Path>| resolve_model_path(spec, dir);
        let file_spec = file.to_str().unwrap();
        let folder_spec = folder.to_str().unwrap();
        assert_eq!(by(file_spec, None).unwrap(), file);
        assert_eq!(by(folder_spec, None).unwrap(), folder.join("model.json"));
        assert!(by(empty.to_str().unwrap(), None)
            .unwrap_err()
            .contains("no model.json"));
        assert_eq!(
            by("named", Some(&models)).unwrap(),
            models.join("named").join("model.json")
        );
        assert_eq!(by("flat", Some(&models)).unwrap(), models.join("flat.json"));
        assert!(by("missing", Some(&models)).is_err());
        assert!(by("named", None).is_err());
        // a name cannot climb out of the models directory
        assert!(by("../alone", Some(&models)).is_err());
        assert!(by("../folder", Some(&models)).is_err());

        // and the network loads from a file or a directory
        assert!(Net::from_path(&file).is_ok());
        assert!(Net::from_path(&folder).is_ok());
        assert!(Net::from_path(&empty).is_err());
    }
}
