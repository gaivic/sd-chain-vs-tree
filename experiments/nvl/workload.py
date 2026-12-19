"""Reconstruct the fixed 240-prompt sample. Requires pyarrow and Internet access."""

import json, hashlib, random, urllib.request, io
from pathlib import Path
import pyarrow.parquet as pq

sources = [
    (
        "gsm8k",
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "main/test-00000-of-00001.parquet",
    ),
    (
        "humaneval",
        "openai/openai_humaneval",
        "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "openai_humaneval/test-00000-of-00001.parquet",
    ),
    (
        "alpaca",
        "tatsu-lab/alpaca",
        "dce01c9b08f87459cf36a430d809084718273017",
        "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet",
    ),
]
items = []
provenance = []
for label, repo, rev, file in sources:
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}"
    raw = urllib.request.urlopen(url, timeout=60).read()
    rows = pq.read_table(io.BytesIO(raw)).to_pylist()
    indices = list(range(len(rows)))
    random.Random(4776).shuffle(indices)
    for i in indices[:80]:
        r = rows[i]
        prompt = (
            r["question"]
            if label == "gsm8k"
            else (
                "Complete the following Python function. Return Python code.\n\n"
                + r["prompt"]
                if label == "humaneval"
                else r["instruction"] + ("\n\n" + r["input"] if r.get("input") else "")
            )
        )
        items.append(
            dict(
                dataset=label,
                source_row=i,
                source_id=r.get("task_id", str(i)),
                prompt=prompt,
                sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            )
        )
    provenance.append(
        dict(
            dataset=label,
            repository=repo,
            revision=rev,
            file=file,
            url=url,
            sha256=hashlib.sha256(raw).hexdigest(),
            sample_count=80,
        )
    )
random.Random(991).shuffle(items)
assert len({x["sha256"] for x in items}) == 240
data = json.dumps(
    dict(seed=4776, sources=provenance, items=items), ensure_ascii=False, indent=2
).encode()
if (
    hashlib.sha256(data).hexdigest()
    != Path(__file__).with_suffix(".sha256").read_text().split()[0]
):
    raise ValueError("Workload checksum mismatch")
with Path("workload-240.json").open("xb") as stream:
    stream.write(data)
