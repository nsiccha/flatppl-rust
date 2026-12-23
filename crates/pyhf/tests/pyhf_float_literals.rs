// `11.399999999999999` and `11.4` are adjacent doubles. A JSON reader that is
// not correctly rounded reads the first as the second.
const PYHF: &str = r#"{
  "channels": [
    { "name": "c",
      "samples": [
        { "name": "s", "data": [11.399999999999999, 2.0],
          "modifiers": [{ "name": "mu", "type": "normfactor", "data": null }] }
      ] }
  ],
  "observations": [{ "name": "c", "data": [11.0, 2.0] }],
  "measurements": [{ "name": "m", "config": { "poi": "mu" } }]
}"#;

#[test]
fn json_numbers_keep_their_nearest_double() {
    let m = flatppl_pyhf::read_pyhf(PYHF).unwrap();
    let text = flatppl_syntax::print_with(&m, flatppl_syntax::Syntax::Minimal);
    assert!(
        text.contains("c_s_nominal = [11.399999999999999, 2.0]"),
        "got:\n{text}"
    );
}
