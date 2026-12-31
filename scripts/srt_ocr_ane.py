"""選用：RapidOCR 找字框，認字改在 Apple 神經引擎上跑（PP-OCRv6 small Core ML 版）。

需要 Apple 晶片的 Mac（macOS 15 以上）、coremltools，以及
https://huggingface.co/bitsbyteslab/PP-OCRv6-Small-CoreML 的下載資料夾（SRT_OCR_ANE_MODEL 指向它）。
沒設定、載入失敗或中途出錯，都用原本的 CPU 認字。
"""
from __future__ import annotations

import math
import os
import sys
import time

WIDTHS = (256, 512, 1024, 2048, 3072)
SPLIT = 9344  # 字表分成兩個輸出，第二個從這裡開始


def decode(logits_0, logits_1, chars: list[str]) -> tuple[str, float]:
    """CTC 解碼；信心值算法同 RapidOCR（取用字元的機率平均），低於門檻的行由 RapidOCR 濾掉。"""
    import numpy as np

    logits = np.concatenate([logits_0, logits_1], axis=1).astype(np.float32)
    if not np.isfinite(logits).all():
        raise RuntimeError("神經引擎輸出含無效數值")
    ids = logits.argmax(1)
    top = logits.max(1, keepdims=True)
    probs = 1 / np.exp(logits - top).sum(1)
    keep = [n for n, c in enumerate(ids) if c and (n == 0 or c != ids[n - 1])]
    if not keep:
        return "", 0.0
    return "".join(chars[ids[n]] for n in keep), float(probs[keep].mean())


class AneRecognizer:
    def __init__(self, model_dir: str):
        with open(os.path.join(model_dir, "ppocrv6_dict.txt"), encoding="utf-8") as f:
            self.chars = ["", *f.read().split("\n")[:18708], " "]
        if len(self.chars) != 18710:
            raise RuntimeError(f"字表長度不對：{len(self.chars)}")
        self.path = os.path.join(model_dir, "rec_inference.mlmodelc")
        self.models = {}
        self._model(WIDTHS[1])

    def _model(self, width: int):
        if width not in self.models:
            import coremltools as ct

            self.models[width] = ct.models.CompiledMLModel(
                self.path, compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=f"w{width}")
        return self.models[width]

    def read(self, img) -> tuple[str, float]:
        import cv2
        import numpy as np

        h, w = img.shape[:2]
        draw = min(WIDTHS[-1], max(8, math.ceil(48 * w / h)))
        width = next(b for b in WIDTHS if b >= draw)
        x = np.zeros((1, 3, 48, width), np.float16)
        x[0, :, :, :draw] = ((cv2.resize(img, (draw, 48)).astype(np.float32) / 255 - 0.5) / 0.5).transpose(2, 0, 1)
        out = self._model(width).predict({"x": x})
        return decode(out["logits_0"][0], out["logits_1"][0], self.chars)


def use_ane(engine) -> bool:
    """把 RapidOCR 的認字換成神經引擎；沒啟用回傳 False，engine 不變。"""
    model_dir = os.environ.get("SRT_OCR_ANE_MODEL", "")
    if not model_dir:
        return False
    try:
        ane = AneRecognizer(os.path.expanduser(model_dir))
        from rapidocr.ch_ppocr_rec import TextRecOutput
    except Exception as exc:
        print(f"  WARNING: 神經引擎認字無法啟用，改用 CPU：{exc}", file=sys.stderr)
        return False

    cpu_rec = engine.text_rec

    def recognize(args):
        start = time.perf_counter()
        imgs = args.img if isinstance(args.img, list) else [args.img]
        try:
            texts, scores = zip(*(ane.read(img) for img in imgs))
        except Exception as exc:
            print(f"  WARNING: 神經引擎認字出錯，之後改用 CPU：{exc}", file=sys.stderr)
            engine.text_rec = cpu_rec
            return cpu_rec(args)
        return TextRecOutput(imgs, texts, scores, (None,) * len(imgs), time.perf_counter() - start)

    engine.text_rec = recognize
    print("  認字使用 Apple 神經引擎", file=sys.stderr)
    return True
