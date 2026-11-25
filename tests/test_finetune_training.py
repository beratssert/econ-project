import importlib.util
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FT = ROOT / "finetune"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_config_documents_method_and_hyperparameters():
    cfg = json.loads((FT / "config.json").read_text())
    assert cfg["base_model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg["lora"]["r"] == 16 and cfg["lora"]["alpha"] == 32
    for k in ("max_seq_length", "epochs", "learning_rate", "seed",
              "gradient_accumulation_steps"):
        assert k in cfg["training"]
    for split in ("train", "dev"):
        assert (FT / cfg["data"][split]).exists()


def test_training_script_renders_chat_records_without_gpu():
    mod = load(FT / "train_qlora.py", "train_qlora")
    recs = mod.load_jsonl(FT / "data" / "dev.jsonl")[:3]

    class Tok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize is False and add_generation_prompt is False
            return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                           for m in messages)
    texts = mod.to_text(recs, Tok())
    assert len(texts) == 3 and all("<|im_start|>assistant\n" in t for t in texts)


def test_bundle_contains_everything_the_notebook_needs(tmp_path):
    mod = load(ROOT / "scripts" / "make_training_bundle.py", "bundle")
    mod.BUNDLE = tmp_path / "b.zip"
    mod.main()
    names = set(zipfile.ZipFile(mod.BUNDLE).namelist())
    assert {"config.json", "train_qlora.py", "data/train.jsonl", "data/dev.jsonl"} <= names
    nb = json.loads((FT / "train_qlora.ipynb").read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert "bist_finetune_bundle.zip" in src and "train_qlora.py" in src


def test_modelfile_is_deterministic_and_uses_adapter():
    mod = load(ROOT / "scripts" / "build_ollama_model.py", "bom")
    text = mod.modelfile("qwen2.5:7b-instruct-q4_K_M", "/x/adapter.gguf",
                         {"temperature": 0.0, "seed": 481, "num_ctx": 8192})
    assert text.splitlines()[:2] == ["FROM qwen2.5:7b-instruct-q4_K_M", "ADAPTER /x/adapter.gguf"]
    assert "PARAMETER temperature 0.0" in text and "PARAMETER seed 481" in text
