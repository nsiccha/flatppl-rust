use flatppl_formula::{DataDocument, DataValue, ModelInfo, Recipe};
use flatppl_wasm_api::{convert_str, import_formula_str, prepare_formula_str};
use serde::Deserialize;

#[derive(Deserialize)]
struct Imported {
    source: String,
    data: DataDocument,
    recipe: Recipe,
    info: ModelInfo,
}

#[test]
fn formula_template_and_recipe_survive_the_json_boundary() -> Result<(), Box<dyn std::error::Error>>
{
    let json = import_formula_str(
        r#"{"formula":"y ~ x + f"}"#,
        Some(include_bytes!(
            "../../formula/tests/fixtures/arrow/training.arrows"
        )),
    )?;
    let imported: Imported = serde_json::from_str(&json)?;
    flatppl_syntax::parse(&imported.source)?;
    assert_eq!(imported.info.training_rows, vec![0, 1, 3]);
    assert_eq!(
        imported.data.constants["x_1"],
        DataValue::Real32(vec![0., 1., 3.])
    );
    let recipe = serde_json::to_string(&imported.recipe)?;
    let prepared = prepare_formula_str(
        &recipe,
        include_bytes!("../../formula/tests/fixtures/arrow/prediction.arrows"),
        "prediction",
    )?;
    let data: DataDocument = serde_json::from_str(&prepared)?;
    assert_eq!(data.rows, vec![0, 2]);
    assert_eq!(data.constants["N"], DataValue::Integer(2));
    assert_eq!(data.constants["x_2"], DataValue::Integers(vec![2, 1]));

    let source = convert_str(
        include_str!("../../formula/tests/fixtures/gaussian.formula.json"),
        "formula",
        "flatppl",
    )?;
    let module = flatppl_syntax::parse(&format!("{source}\nexpected_N = external(posintegers)\n"))?;
    let rhs = |name| {
        module
            .bindings()
            .find(|(_, binding)| module.resolve(binding.name) == name)
            .unwrap()
            .1
            .rhs
    };
    assert!(module.structural_eq(rhs("N"), rhs("expected_N")));
    Ok(())
}

#[test]
fn preview_table_and_generate_a_relative_data_file() -> Result<(), Box<dyn std::error::Error>> {
    use flatppl_wasm_api::{formula_files_str, formula_table_str};
    use serde_json::{Value, json};

    let data: Value = serde_json::from_str(&formula_table_str(
        "json",
        br#"{"x":[1,2,null,4],"y":[2.1,4.3,6.1,8.0],"unused":[null,1,1,1]}"#,
    )?)?;
    let spec = json!({"formula":"y ~ x","data":data});
    let files: Value = serde_json::from_str(&formula_files_str(&spec.to_string(), "data.json")?)?;
    let source = files["source"].as_str().unwrap();
    flatppl_syntax::parse(source)?;
    assert!(source.contains(r#"load_data("data.json","#));
    assert_eq!(files["data"]["x_1"], json!([1, 2, 4]));
    assert_eq!(files["info"]["training_rows"], json!([0, 1, 3]));
    assert_eq!(files["info"]["has_improper_prior"], true);
    serde_json::from_value::<Recipe>(files["recipe"].clone())?;
    let arrow = formula_table_str(
        "arrow",
        include_bytes!("../../formula/tests/fixtures/arrow/training.arrows"),
    )?;
    serde_json::from_str::<flatppl_formula::Table>(&arrow)?;
    assert!(formula_table_str("json", br#"[{"x":[1]}]"#).is_err());
    Ok(())
}
