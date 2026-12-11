"""HTTP API for the demo shop. Routes only; behaviour lives in api/catalogue.py.

Usage (from the repo root):
    .venv/bin/uvicorn api.server:app --port 8410          # real data if present
    DATA_MODE=synthetic .venv/bin/uvicorn api.server:app --port 8410  # 302 fake items, no model

Run ONE worker. Stock lives in this process's memory; two workers would be
two shops that disagree about what is sold.

Offline: FashionCLIP loads from the local Hugging Face cache
(HF_HUB_OFFLINE=1 is set below), and nothing here calls the network.
"""

from __future__ import annotations

import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the no-network claim, enforced
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402

from .catalogue import BadRequest, Catalogue, Item, NotFound, Settings, SoldOut, items_from_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("lastpiece.api")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # a phone photo; anything bigger is not a listing


def build_catalogue(cfg: dict, mode: str) -> Catalogue:
    settings = Settings.from_config(cfg, ROOT)
    paths = cfg["paths"]
    real_files = [ROOT / paths[k] for k in ("manifest", "image_embeddings", "text_embeddings", "item_ids")]
    if mode == "real" or (mode == "auto" and all(p.is_file() for p in real_files)):
        from src.data.dataset import load_manifest
        from src.encoders.clip_encoder import ClipEncoder
        from src.index.faiss_index import VectorIndex

        manifest = load_manifest(ROOT / paths["manifest"])
        index = VectorIndex.from_embeddings(*real_files[1:], settings.alpha)
        enc = cfg["encoder"]
        encoder = ClipEncoder(enc["model_name"], "cpu", enc["batch_size"])  # serving is CPU (CLAUDE.md)
        try:
            encoder.load()
        except Exception as e:  # weights not cached: browsing still works
            log.warning("FashionCLIP unavailable (%s); text/photo search and selling disabled", e)
            encoder = None
        items = items_from_manifest(manifest, ROOT / paths["raw_dir"])
        log.info("real catalogue: %d items", len(items))
        return Catalogue(index, items, settings, encoder)

    from app.fake_index import build_fake_index
    from src.index.faiss_index import VectorIndex

    fake = build_fake_index(settings.seed)
    ids = fake.all_item_ids()
    index = VectorIndex(dim=fake.get_vector(ids[0]).shape[0])
    index.build(np.stack([fake.get_vector(i) for i in ids]), ids)
    items = []
    for p in fake.all_products():
        category = p.title.split(" #")[0].removeprefix(p.colour).strip()
        items.append(Item(p.item_id, p.title, category, p.colour))

    def thumbnail(item_id: str) -> bytes:
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(fake.get_product(item_id).thumbnail).resize((256, 256)).save(buf, "PNG")
        return buf.getvalue()

    log.info("synthetic catalogue: %d items (no encoder)", len(items))
    return Catalogue(index, items, settings, None, thumbnail)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = yaml.safe_load((ROOT / os.environ.get("LASTPIECE_CONFIG", "config.yaml")).read_text())
    app.state.cat = build_catalogue(cfg, os.environ.get("DATA_MODE", "auto"))
    app.state.cat.warm_up()
    yield


# FastAPI >= 0.16x instruments every request with OpenTelemetry when any
# provider is registered. Off: the demo makes no network calls, and the hook
# also crashes against the opentelemetry version in this venv.
_NO_TELEMETRY = {"tracing": False, "metrics": False, "logs": False, "operation_spans": False}
app = FastAPI(title="LastPiece demo API", lifespan=lifespan, telemetry=_NO_TELEMETRY)


def cat() -> Catalogue:
    return app.state.cat


def _call(fn, *args, **kwargs):
    """Map catalogue errors to HTTP. Sync on purpose: FastAPI runs sync
    routes on its thread pool, and the catalogue serialises them."""
    try:
        return fn(*args, **kwargs)
    except NotFound as e:
        raise HTTPException(404, f"no item {e}") from e
    except SoldOut as e:
        raise HTTPException(409, "sold: this piece has just been bought") from e
    except BadRequest as e:
        raise HTTPException(400, str(e)) from e


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "image too large (max 10 MB)")
    return data


@app.get("/api/stats")
def stats():
    return cat().stats()


@app.get("/api/feed")
def feed():
    return cat().feed()


@app.get("/api/browse")
def browse(category: str, page: int = Query(0, ge=0)):
    return _call(cat().browse, category, page)


@app.get("/api/items/{item_id}")
def item(item_id: str):
    return _call(cat().item, item_id)


@app.get("/api/items/{item_id}/similar")
def similar(item_id: str, lam: float | None = Query(None, alias="lambda")):
    return _call(cat().similar, item_id, lam)


@app.get("/api/items/{item_id}/compare")
def compare(item_id: str):
    return _call(cat().compare, item_id)


@app.post("/api/items/{item_id}/buy")
def buy(item_id: str):
    return _call(cat().buy, item_id)


@app.get("/api/explain")
def explain(item: str | None = None, q: str | None = None, sold: float = 0.0,
            lam: float | None = Query(None, alias="lambda")):
    """One query through every stage, for the How it works page. Sandboxed:
    the sold fraction applies to a copy of the stock, never the shop's."""
    return _call(cat().explain, item, q, sold, lam)


@app.get("/api/search")
def search(q: str, drop: list[str] = Query(default=[]), lam: float | None = Query(None, alias="lambda"),
           exact: bool = False):
    return _call(cat().search_text, q, drop, lam, exact)


@app.post("/api/search/image")
async def search_image(file: UploadFile = File(...), lam: float | None = Query(None, alias="lambda")):
    data = await _read_upload(file)
    return _call(cat().search_image, data, lam)


@app.post("/api/sell")
async def sell(
    file: UploadFile = File(...),
    category: str = Form(...),
    colour: str = Form(...),
    title: str = Form(""),
    brand: str = Form(""),
    gender: str = Form(""),
    usage: str = Form(""),
):
    data = await _read_upload(file)
    return _call(cat().sell, data, category=category, colour=colour, title=title,
                 brand=brand, gender=gender, usage=usage)


@app.get("/api/options")
def options():
    """Choices for the Sell form: the catalogue's own categories and colours,
    so a new listing uses the same labels the filters understand."""
    return cat().options()


@app.post("/api/reset")
def reset():
    return cat().reset()


@app.get("/api/images/{item_id}")
def image(item_id: str):
    src, media = _call(cat().image, item_id)
    headers = {"Cache-Control": "public, max-age=86400"}
    if isinstance(src, Path):
        return FileResponse(src, media_type=media, headers=headers)
    return Response(src, media_type=media, headers=headers)
