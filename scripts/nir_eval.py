"""Evaluate stripped RGB checkpoints first. Opt in to the untouched four-band model separately."""
import gc
import json
import sys

import torch
from safetensors.torch import load_file, save_file

from qwen_rs.data import Instructions
from qwen_rs.runtime import evaluate, open_checkpoint
from scripts.land_experiment import CATEGORIES, check_broad, Overlap
from scripts.land_gallery import jpeg
from scripts.review_cases import mask_uri
from scripts.night import atomic, checksum, check_val, parse, require
from scripts.nir_experiment import ROOT, BANDS, DATA, VALID, VAL_NIR, MODES, folder, plan
from scripts.scene_experiment import DATA as FINE, HASHES


def export_rgb(source, destination):
    """Preserve all shared tensors verbatim and discard the optional encoder and gate."""
    src = source/"rs.safetensors"
    sha = checksum(src)
    config = parse(source/"rs.json")
    require(config["tuning"].get("spectral"), "Expected spectral weights")
    config["tuning"]["spectral"] = False
    config["exported_from_sha256"] = sha
    config["training_nir_mode"] = config.pop("nir_mode")
    config["nir_mode"] = "rgb"
    for k in ("nir_index_sha", "nir_images", "nir_kd_weight"):
        config.pop(k, None)
    weights = load_file(str(src))
    keep = {k: v for k, v in weights.items() if not k.startswith("spectral.")}
    require(0 < len(keep) < len(weights), "Inconsistent spectral state")
    dest = destination/"rs.safetensors"
    destination.mkdir(exist_ok=True, parents=True)
    if not dest.is_file():
        save_file(keep, str(destination/"weights.tmp"))
        (destination/"weights.tmp").replace(dest)
    file = dest.with_name("rs.json")
    if not file.exists():
        atomic(file, json.dumps(config, indent=2))
    saved = load_file(str(dest))
    require(config == parse(file) and saved.keys() == keep.keys() and
            all(torch.equal(saved[k], v) for k, v in keep.items()), "RGB export mismatch")
    return destination


def phases(name):
    return ("broad", "reword", "fine") + (() if MODES[name][0] == "rgb" else ("fused",))


def rgb_path(name):
    return folder(name)/("final" if MODES[name][0] == "rgb" else "rgb-only")


def protocol(name, phase):
    source = parse(folder(name)/"checked.json")["sha256"]
    weights = folder(name)/"final" if phase == "fused" else rgb_path(name)
    return dict(split="val", variant=phase, weight=checksum(weights/"rs.safetensors"), source_weight=source,
                threshold=.3, side=768, manifest=HASHES["val"] if phase == "fine" else VALID,
                nir_index=VAL_NIR if phase == "fused" else None)


def validate(r, expected):
    require(all(r.get(k) == v for k, v in expected.items()), "Incorrect evaluation protocol")
    m = r["metrics"]["segment/default"]
    require(sum(r["true_by_predicted"]["segment"].values()) == m["n"] and
            r["true_by_predicted"]["segment"]["segment"] == m["routed"], "Route counts changed")
    if expected["variant"] != "fine":
        return check_broad(r, expected["weight"], expected["variant"])
    require(m["n"] == 800 and len(r["by_source"]) == 26, "Incomplete fine-label evaluation")
    for k in ("tp", "fp", "fn", "routed", "n"):
        require(sum(x[k] for x in r["by_source"].values()) == m[k], "Fine-label totals changed")
    return {k: (v["n"], v["tp"]+v["fn"]) for k, v in r["by_source"].items()}


def checked(name, phase):
    path = ROOT/"scores"/name/(phase+".json")
    require(phase in phases(name) and parse(path.with_suffix(".checked.json")) == {"result": checksum(path)},
            "Unchecked result")
    report = parse(path)
    return report, validate(report, protocol(name, phase))


class Examples(Overlap):
    """Keep the first positive and empty request per class, regardless of the prediction."""
    def __init__(self, dataset, labels=CATEGORIES, title="近红外实验"):
        super().__init__(dataset)
        self.labels, self.title = labels, title
        self.cases = {}

    def __call__(self, sample, mask):
        super().__call__(sample, mask)
        code = self.rows[sample["id"]][0]
        target = sample["target"][0, 0].numpy() > 0
        empty = not target.any()
        key = (code, empty)
        if key not in self.cases:
            name = self.title+" · "+self.labels[code-1]+(" · 空标注" if empty else " · 有目标")
            self.cases[key] = dict(name=name, prompt=sample["prompt"], size=sample["size"], task="segment",
                                   truth=mask_uri(target*255), image=jpeg(sample["native"][0]),
                                   prediction=mask_uri(mask.numpy()*255))

    def save(self, path, report):
        require(len(self.cases) == 2*len(self.labels), "Incomplete gallery")
        wrong = {x["prompt"] for x in report["route_errors"]}
        items = [self.cases[k] for k in sorted(self.cases)]
        for item in items:
            if item["prompt"] in wrong:
                item["prediction"] = None
        atomic(path, json.dumps(dict(weight=report["weight"], variant=report["variant"], items=items),
                                ensure_ascii=False))
        report["example_digest"] = checksum(path)


def measure(model, phase, expected, dest):
    fine = phase == "fine"
    fused = phase == "fused"
    data = FINE/"half" if fine else DATA
    check_val(data, expected["manifest"])
    ds = Instructions(data, "val", 768, True)
    order = {g: i for i, g in enumerate(sorted({r["group"] for r, *_ in ds.items}))}
    observer = None if fine else Overlap(ds) if phase == "reword" else Examples(ds)
    calls = []
    if fused:
        index = BANDS/"val.json"
        require(checksum(index) == VAL_NIR and ds.enable_nir(index) == 500, "Missing validation bands")
        hook = model.spectral.register_forward_hook(lambda *_: calls.append(1))
    else:
        require(model.spectral is None and not ds.nir_files, "Non-RGB path active")

    def samples():
        for i, (row, *_) in enumerate(ds.items):
            sample = ds[i]
            require(("nir" in sample) == fused, "Unexpected auxiliary input")
            sample["source"] = str(row["foreground"])
            if not fine:
                sample["source"] += "@"+str(order[row["group"]])
            if phase == "reword":
                sample["prompt"] = f'把属于{row["query"]}的像素标出来。'
            yield sample
    try:
        report = evaluate(model, samples(), torch.device("cuda"), .3, diagnostics=True, segment_observer=observer)
    finally:
        if fused:
            hook.remove()
    if fused:
        require(len(calls) == report["metrics"]["segment/default"]["routed"], "Missing NIR forwards")
    if observer:
        report["overlap"] = observer.hits.tolist()
    report.update(**expected)
    validate(report, expected)
    if isinstance(observer, Examples):
        observer.save(dest/("private-"+phase+".json"), report)
    return report


def run(name):
    require(torch.cuda.device_count() == 1, "Single GPU evaluation required")
    torch.set_num_threads(2)
    base = folder(name)
    require(parse(base.with_suffix(".plan.json")) == plan(name), "Plan drift")
    require(checksum(base/"final/rs.safetensors") == parse(base/"checked.json")["sha256"], "Unverified model")
    if MODES[name][0] != "rgb":
        export_rgb(base/"final", rgb_path(name))
    dest = ROOT/"scores"/name
    dest.mkdir(parents=True, exist_ok=True)
    net, current = None, None
    truth = {}
    for phase in phases(name):
        path = dest/(phase+".json")
        expected = protocol(name, phase)
        if not path.is_file():
            active = base/"final" if phase == "fused" else rgb_path(name)
            if active != current:
                del net
                gc.collect()
                torch.cuda.empty_cache()
                net, cfg = open_checkpoint(active, torch.device("cuda"))
                require(not cfg["smoke"] and cfg["size"] == 768 and
                        (net.spectral is not None) == (phase == "fused"), "Wrong model")
                current = active
            result = measure(net, phase, expected, dest)
            atomic(path, json.dumps(result, ensure_ascii=False, indent=2))
        result = parse(path)
        counts = validate(result, expected)
        key = "fine" if phase == "fine" else "broad"
        require(truth.setdefault(key, counts) == counts, "Unequal label counts")
        if name == "rgb":
            previous = base/("scenes" if phase == "fine" else phase)
            old = parse(previous/"result.json")
            require(old["metrics"] == result["metrics"] and old["by_source"] == result["by_source"],
                    "Historical RGB control did not reproduce")
        atomic(path.with_suffix(".checked.json"), json.dumps({"result": checksum(path)}))
        print(name, phase, result["metrics"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
