from pathlib import Path
import importlib.util
import json
import time
import csv

root = Path(__file__).resolve().parents[2]
path = root / "scott/scripts/11_scott_qwen_v3_12_1.py"
spec = importlib.util.spec_from_file_location("scott_backend", path)
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
print("Backend:", b.__file__, flush=True)
assert hasattr(b, "ollama_qwen3_choice"), "Backend non aggiornato"
questions = ["Analizza l’Italia nel 2023", "Quali fattori innalzano la stima in Italia nel 2023?", "Quali fattori riducono la stima in Italia nel 2023?", "Analizza la Francia nel 2022", "Analizza la Germania nel 2023", "Analizza la Spagna nel 2021"]
rows = []
for model in ("qwen2.5:3b", "qwen3:4b"):
    for q in questions:
        log = b.ASSIST_DIR / "last_response.json"
        start = time.perf_counter()
        answer = b.answer_question(q, model=model)
        elapsed = time.perf_counter() - start
        d = json.loads(log.read_text(encoding="utf-8")) if log.exists() else {}
        assert d.get("question") == q and d.get("model") == model, (q, answer)
        source = d.get("source", "")
        rows.append(dict(model=model, question=q, source=source, valid_choice=source.startswith("Qwen/Ollama +"), fallback=source.startswith("Fallback"), seconds=round(elapsed, 3)))
        print(rows[-1], flush=True)
out = root / "outputs/scott/reviewer_qwen_comparison_nonstream.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for model in ("qwen2.5:3b", "qwen3:4b"):
    r = [x for x in rows if x["model"] == model]
    print(model, "valid:", sum(x["valid_choice"] for x in r), "/", len(r), "fallback:", sum(x["fallback"] for x in r), "mean seconds:", round(sum(x["seconds"] for x in r)/len(r), 2))
