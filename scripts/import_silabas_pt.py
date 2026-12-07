"""Importa o dataset silabas-pt.

Fonte: repo polvoazul/silabas-pt (branch master), original Portal da
Língua Portuguesa. Arquivo: syls.csv, 181.560 linhas.

O arquivo cru NÃO é commitado neste repo: licença desconhecida,
redistribuição restrita — ver data/manifests/sources.json. Ele fica
em data/raw/silabas_pt/syls.csv (gitignored).

Uso:
    python scripts/import_silabas_pt.py [--force] [--url URL]
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URL = "https://raw.githubusercontent.com/polvoazul/silabas-pt/master/syls.csv"
RAW_PATH = ROOT / "data" / "raw" / "silabas_pt" / "syls.csv"
MANIFEST = ROOT / "data" / "manifests" / "sources.json"


def manifest_sha256():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for src in data["sources"]:
        if src["name"] == "silabas-pt":
            return src["sha256"], src["rows"]
    raise SystemExit("silabas-pt não encontrado no manifesto")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Importa o silabas-pt.")
    ap.add_argument("--force", action="store_true",
                    help="Baixa de novo mesmo que o arquivo já exista.")
    ap.add_argument("--url", default=DEFAULT_URL, help="URL do syls.csv")
    args = ap.parse_args(argv)

    expected_sha, expected_rows = manifest_sha256()
    if RAW_PATH.exists() and not args.force:
        got = sha256_file(RAW_PATH)
        if got == expected_sha:
            print(f"OK: {RAW_PATH} já existe e o SHA256 bate ({got[:12]}…).")
            return 0
        print(f"AVISO: SHA256 diferente do manifesto ({got[:12]}…), a baixar de novo.")

    print(f"A baixar {args.url} ...")
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(args.url, RAW_PATH)
    except Exception as exc:  # noqa: BLE001 - erro de rede, reportar e sair
        print(f"ERRO a baixar o dataset: {exc}", file=sys.stderr)
        print("Baixe manualmente e coloque em data/raw/silabas_pt/syls.csv",
              file=sys.stderr)
        return 1
    got = sha256_file(RAW_PATH)
    n_lines = sum(1 for _ in open(RAW_PATH, encoding="utf-8")) - 1
    print(f"Guardado em {RAW_PATH} ({n_lines} linhas, SHA256 {got[:12]}…).")
    if got != expected_sha:
        print(f"AVISO: SHA256 não bate com o manifesto ({expected_sha[:12]}…).",
              file=sys.stderr)
        return 1
    if n_lines != expected_rows:
        print(f"AVISO: esperava {expected_rows} linhas, vieram {n_lines}.",
              file=sys.stderr)
    print("OK: dataset importado e verificado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
