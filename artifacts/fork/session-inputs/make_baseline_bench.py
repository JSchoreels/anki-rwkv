import sys
src, dst = sys.argv[1], sys.argv[2]
lines = open(src, encoding="utf-8").read().split("\n")
text = "\n".join(lines)
head = text[:text.index("/// The feature builder with session inputs against")]
mid = text[text.index("fn model_path() -> PathBuf {"):text.index("/// The model's width is its switch")]
tail = text[text.index("// ---------------------------------------------------------------------------"):]
out = head + mid + tail
out = out.replace("use super::session_inputs::SESSION_FEATURES;\n", "const SESSION_FEATURES: usize = 6;\n")
out = out.replace("use super::session_inputs::SESSION_FEATURE_OFFSET;\n", "")
out = out.replace("                show_millis: Some(show),\n", "")
out = out.replace("FeatureState::new(session_inputs)", "FeatureState::default()")
out = out.replace("let session_weights = weights_with_session_columns();", "let session_weights = WeightMap::load(&model_path()).unwrap();")
out = out.replace("[false, true]", "[false]").replace("[true, false]", "[false]")
out = "#![allow(dead_code, unused_imports, unused_variables)]\n" + out
open(dst, "w", encoding="utf-8", newline="\n").write(out)
print(out.count("show_millis"), "show_millis left")
