"""
Smart Cart Pro v3 — Production AI POS System
=============================================
Fixes in v3:
  - No more crashes: robust try/except everywhere, safe numpy handling
  - Fast detection: model.predict() not model.track() (no tracker lag)
  - Full-frame scanning — NO restricted zone
  - ALL objects detected; unknown ones show "NOT IN STORE" banner
  - Cooldown replaces track memory (simpler, crash-proof)
  - On-screen key guide panel always visible
  - Right-side cart panel with smooth layout
  - Discount input via OpenCV (no tkinter dependency)
  - Receipt shown in OpenCV window (no tkinter dependency)
  - Cross-platform (Windows / Mac / Linux)
"""

import cv2
import json
import csv
import sys
import threading
import time
import logging
import argparse
from datetime import datetime
from pathlib import Path

# ── Optional deps ────────────────────────────────────────────
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    from ultralytics import YOLO
except ImportError:
    print("[FATAL] Run:  pip install ultralytics")
    sys.exit(1)

import numpy as np

# ── Logging setup ────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
_log_file = Path("logs") / f"session_{datetime.now():%Y%m%d_%H%M%S}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(_log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("SmartCart")

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
DEFAULT_CFG = {
    "model":            "yolov8n.pt",
    "camera_index":     0,
    "confidence":       0.45,
    "iou":              0.45,
    "stable_seconds":   0.9,       # seconds item must stay visible before adding
    "cooldown_seconds": 2.0,       # seconds before same item can be added again
    "max_cart_items":   30,
    "frame_width":      1280,
    "frame_height":     720,
    "fullscreen":       False,
    "tax_rate":         0.08,
    "currency_symbol":  "$",
    "receipt_dir":      "receipts",
    "screenshot_dir":   "screenshots",
    "discount_codes": {
        "SAVE10":  0.10,
        "HALFOFF": 0.50,
        "VIP20":   0.20,
        "STAFF":   0.30,
    },
    "products": {
        "bottle":       {"price": 2.50,  "stock": 20, "category": "Drink"},
        "cup":          {"price": 1.00,  "stock": 20, "category": "Drink"},
        "wine glass":   {"price": 3.00,  "stock": 10, "category": "Drink"},
        "book":         {"price": 5.00,  "stock": 10, "category": "Media"},
        "cell phone":   {"price": 300.0, "stock": 5,  "category": "Electronics"},
        "laptop":       {"price": 800.0, "stock": 3,  "category": "Electronics"},
        "keyboard":     {"price": 25.0,  "stock": 10, "category": "Electronics"},
        "mouse":        {"price": 15.0,  "stock": 10, "category": "Electronics"},
        "remote":       {"price": 12.0,  "stock": 8,  "category": "Electronics"},
        "tv":           {"price": 350.0, "stock": 3,  "category": "Electronics"},
        "scissors":     {"price": 3.50,  "stock": 20, "category": "Stationery"},
        "backpack":     {"price": 45.0,  "stock": 5,  "category": "Accessories"},
        "umbrella":     {"price": 14.0,  "stock": 8,  "category": "Accessories"},
        "handbag":      {"price": 55.0,  "stock": 4,  "category": "Accessories"},
        "suitcase":     {"price": 90.0,  "stock": 3,  "category": "Accessories"},
        "tie":          {"price": 20.0,  "stock": 6,  "category": "Clothing"},
        "clock":        {"price": 22.0,  "stock": 5,  "category": "Home"},
        "vase":         {"price": 18.0,  "stock": 5,  "category": "Home"},
        "potted plant": {"price": 12.0,  "stock": 8,  "category": "Home"},
        "apple":        {"price": 0.80,  "stock": 30, "category": "Food"},
        "banana":       {"price": 0.50,  "stock": 30, "category": "Food"},
        "orange":       {"price": 0.90,  "stock": 30, "category": "Food"},
        "sandwich":     {"price": 4.50,  "stock": 10, "category": "Food"},
        "pizza":        {"price": 12.0,  "stock": 5,  "category": "Food"},
        "donut":        {"price": 1.50,  "stock": 20, "category": "Food"},
        "cake":         {"price": 15.0,  "stock": 3,  "category": "Food"},
        "hot dog":      {"price": 3.00,  "stock": 10, "category": "Food"},
        "chair":        {"price": 75.0,  "stock": 4,  "category": "Furniture"},
        "couch":        {"price": 500.0, "stock": 2,  "category": "Furniture"},
        "toothbrush":   {"price": 2.00,  "stock": 20, "category": "Health"},
        "teddy bear":   {"price": 18.0,  "stock": 6,  "category": "Toys"},
        "sports ball":  {"price": 8.0,  "stock": 10, "category": "Sports"},
        "baseball bat": {"price": 22.0,  "stock": 5,  "category": "Sports"},
        "skateboard":   {"price": 45.0,  "stock": 3,  "category": "Sports"},
        "surfboard":    {"price": 120.0, "stock": 2,  "category": "Sports"},
    },
}


def load_config(path="config.yaml") -> dict:
    import copy
    cfg = copy.deepcopy(DEFAULT_CFG)
    if HAS_YAML and Path(path).exists():
        try:
            with open(path, encoding="utf-8") as f:
                user = yaml.safe_load(f) or {}
            if "products" in user:
                cfg["products"].update(user.pop("products"))
            if "discount_codes" in user:
                cfg["discount_codes"].update(user.pop("discount_codes"))
            cfg.update(user)
            log.info(f"Config loaded: {path}")
        except Exception as e:
            log.error(f"Config load failed ({e}), using defaults")
    return cfg


# ─────────────────────────────────────────────────────────────
# AUDIO — non-blocking, cross-platform
# ─────────────────────────────────────────────────────────────
def play_sound(kind: str = "add"):
    def _play():
        try:
            import winsound
            tones = {
                "add":     [(1000, 100)],
                "remove":  [(500,  100)],
                "error":   [(300,  250)],
                "bill":    [(800, 80), (1000, 80), (1200, 120)],
                "unknown": [(400,  150)],
            }
            for freq, dur in tones.get(kind, [(800, 100)]):
                winsound.Beep(freq, dur)
        except Exception:
            sys.stdout.write("\a")
            sys.stdout.flush()
    threading.Thread(target=_play, daemon=True).start()


# ─────────────────────────────────────────────────────────────
# CART  (thread-safe)
# ─────────────────────────────────────────────────────────────
class Cart:
    def __init__(self, cfg: dict):
        self._lock         = threading.Lock()
        self._items: dict  = {}
        self._history: list= []
        self.cfg           = cfg
        self.products      = cfg["products"]
        self.discount_pct  = 0.0
        self.discount_code = ""
        self.session_start = time.time()

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._items)

    @property
    def total_qty(self) -> int:
        with self._lock:
            return sum(self._items.values())

    def qty_of(self, label: str) -> int:
        with self._lock:
            return self._items.get(label, 0)

    def add(self, label: str) -> str:
        """Returns 'ok' | 'stock' | 'full' | 'unknown'"""
        with self._lock:
            if label not in self.products:
                return "unknown"
            stock = self.products[label].get("stock", 999)
            qty   = self._items.get(label, 0)
            if qty >= stock:
                return "stock"
            if sum(self._items.values()) >= self.cfg["max_cart_items"]:
                return "full"
            self._items[label] = qty + 1
            self._history.append({"ts": time.time(), "action": "add", "item": label})
            log.info(f"+ {label} (x{self._items[label]})")
            play_sound("add")
            return "ok"

    def remove_last(self):
        with self._lock:
            for entry in reversed(self._history):
                if entry["action"] == "add" and entry["item"] in self._items:
                    lbl = entry["item"]
                    self._items[lbl] -= 1
                    if self._items[lbl] <= 0:
                        del self._items[lbl]
                    self._history.append({"ts": time.time(), "action": "undo", "item": lbl})
                    log.info(f"Undo: {lbl}")
                    play_sound("remove")
                    return lbl
        return None

    def clear(self):
        with self._lock:
            self._items.clear()
            self._history.append({"ts": time.time(), "action": "clear", "item": ""})
        log.info("Cart cleared")

    def apply_discount(self, code: str) -> bool:
        codes = self.cfg.get("discount_codes", {})
        if code.upper() in codes:
            self.discount_pct  = codes[code.upper()]
            self.discount_code = code.upper()
            return True
        return False

    def subtotal(self) -> float:
        with self._lock:
            return sum(self.products[k]["price"] * v for k, v in self._items.items())

    def discount_amount(self) -> float:
        return self.subtotal() * self.discount_pct

    def tax(self) -> float:
        return self.subtotal() * self.cfg.get("tax_rate", 0.0)

    def total(self) -> float:
        return self.subtotal() - self.discount_amount() + self.tax()


# ─────────────────────────────────────────────────────────────
# DETECTION ENGINE
# ─────────────────────────────────────────────────────────────
class DetectionEngine:
    """
    Time-window stability: object must be continuously visible for
    `stable_seconds` before it's added. Per-item cooldown prevents
    repeated additions. Full frame — no restricted scan zone.
    Unknown products flagged but never added.
    Duplicate items (already in cart) are flagged for confirmation
    instead of being silently re-added.
    """
    def __init__(self, cfg: dict, cart: Cart):
        self.cfg            = cfg
        self.cart           = cart
        self.products       = cfg["products"]
        self._stable_secs   = cfg.get("stable_seconds",   1.2)
        self._cooldown_secs = cfg.get("cooldown_seconds",  4.0)
        self._first_seen: dict  = {}
        self._last_added: dict  = {}
        self._prev_labels: set  = set()
        self.unknown_this_frame: list = []
        # Items waiting for user confirmation before re-adding
        self.pending_confirm: str | None = None

    def reset(self):
        self._first_seen.clear()
        self._last_added.clear()
        self._prev_labels.clear()
        self.unknown_this_frame.clear()
        self.pending_confirm = None

    def confirm_duplicate(self, label: str, confirmed: bool):
        """Called by main loop after user responds to confirmation popup."""
        self.pending_confirm = None
        if confirmed:
            result = self.cart.add(label)
            if result == "ok":
                self._last_added[label] = time.time()
                # Reset stability so camera must re-detect before another add
                self._first_seen.pop(label, None)
                return label
            elif result in ("stock", "full"):
                play_sound("error")
        else:
            # User said No — apply a long cooldown so it won't prompt again immediately
            self._last_added[label] = time.time() + self._cooldown_secs * 3
            self._first_seen.pop(label, None)
        return None

    def process(self, detections: list) -> list:
        # Don't process new detections while a confirmation is pending
        if self.pending_confirm is not None:
            return []

        added   = []
        self.unknown_this_frame = []
        now     = time.time()
        current = set(detections)

        # Drop stability timer for objects that disappeared
        for gone in self._prev_labels - current:
            self._first_seen.pop(gone, None)

        for label in current:
            if label not in self.products:
                self.unknown_this_frame.append(label)
                continue

            if label not in self._first_seen:
                self._first_seen[label] = now

            if now - self._first_seen[label] < self._stable_secs:
                continue

            if now - self._last_added.get(label, 0.0) < self._cooldown_secs:
                continue

            # Item already in cart → ask for confirmation instead of auto-adding
            if self.cart.qty_of(label) > 0:
                self.pending_confirm = label
                log.info(f"Duplicate detected: {label} — awaiting confirmation")
                play_sound("unknown")
                return []   # pause processing until resolved

            result = self.cart.add(label)
            if result == "ok":
                self._last_added[label] = now
                # Reset so camera must re-detect cleanly before another add
                self._first_seen.pop(label, None)
                added.append(label)
            elif result in ("stock", "full"):
                play_sound("error")

        self._prev_labels = current
        return added


# ─────────────────────────────────────────────────────────────
# HUD RENDERER
# ─────────────────────────────────────────────────────────────
class HUD:
    F1 = cv2.FONT_HERSHEY_DUPLEX
    F2 = cv2.FONT_HERSHEY_SIMPLEX

    # BGR colours
    C_BG      = (14, 14, 22)
    C_BORDER  = (0, 210, 210)
    C_TITLE   = (0, 245, 245)
    C_WHITE   = (220, 220, 220)
    C_GREEN   = (40, 220, 80)
    C_RED     = (50, 50, 230)
    C_YELLOW  = (0, 210, 230)
    C_GREY    = (110, 110, 120)
    C_ORANGE  = (0, 140, 255)

    CART_W  = 360
    GUIDE_W = 230
    GUIDE_H = 258

    def __init__(self, cfg: dict, cart: Cart):
        self.cfg   = cfg
        self.cart  = cart
        self._flash: dict          = {}     # label -> expire time
        self._notif: list          = []     # (text, expire, colour)
        self._unknown_labels: list = []
        self._unknown_expire       = 0.0
        self._scan_angle           = 0

    def flash_ok(self, label: str):
        self._flash[label] = time.time() + 1.5

    def notify(self, text: str, color=None, duration=2.5):
        if color is None:
            color = self.C_GREEN
        self._notif.append((text, time.time() + duration, color))

    def set_unknown(self, labels: list):
        if labels:
            self._unknown_labels = list(labels)
            self._unknown_expire = time.time() + 2.5

    # ── helpers ──────────────────────────────────
    def _alpha_rect(self, frame, x1, y1, x2, y2, color, alpha=0.82):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return
        roi = frame[y1:y2, x1:x2]
        overlay = roi.copy()
        cv2.rectangle(overlay, (0, 0), (x2 - x1, y2 - y1), color, -1)
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
        frame[y1:y2, x1:x2] = roi

    def _txt(self, frame, text, x, y, font=None, scale=0.48,
             color=None, thick=1):
        if font is None:  font  = self.F2
        if color is None: color = self.C_WHITE
        cv2.putText(frame, str(text), (x, y), font, scale, color, thick,
                    cv2.LINE_AA)

    # ── cart panel (right side) ──────────────────
    def _cart_panel(self, frame):
        fh, fw = frame.shape[:2]
        pw = self.CART_W
        px = fw - pw - 8
        py = 8
        ph = fh - 16

        self._alpha_rect(frame, px, py, px + pw, py + ph, self.C_BG)
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), self.C_BORDER, 1)

        # Title bar
        cv2.rectangle(frame, (px, py), (px + pw, py + 38), self.C_BORDER, -1)
        self._txt(frame, " SMART CART PRO",
                  px + 8, py + 27, self.F1, 0.62, (10, 10, 10), 2)

        sym    = self.cfg["currency_symbol"]
        cursor = py + 56
        items  = self.cart.snapshot()

        if not items:
            self._txt(frame, "  Scan an item to begin...",
                      px + 8, cursor + 14, color=self.C_GREY)
            cursor += 30
        else:
            for label, qty in list(items.items())[:14]:
                price = self.cart.products[label]["price"]
                cost  = price * qty
                now   = time.time()

                row_col = self.C_WHITE
                if label in self._flash and self._flash[label] > now:
                    t = (self._flash[label] - now) / 1.5
                    row_col = (40, int(80 + 175 * t), 40)

                stock = self.cart.products[label].get("stock", 999)
                if qty >= stock:
                    self._txt(frame, "MAX", px + pw - 40, cursor + 14,
                              scale=0.38, color=self.C_RED)

                name_display = label[:18]
                self._txt(frame, f"  {name_display}", px + 8,  cursor + 14, color=row_col)
                self._txt(frame, f"x{qty}",           px + 225, cursor + 14, color=self.C_YELLOW)
                self._txt(frame, f"{sym}{cost:>7.2f}", px + pw - 82, cursor + 14,
                          color=self.C_GREEN)
                cursor += 26

        # Totals area pinned near bottom
        bottom_start = max(cursor + 10, py + ph - 160)
        cv2.line(frame, (px + 8, bottom_start),
                 (px + pw - 8, bottom_start), self.C_GREY, 1)
        cursor = bottom_start + 16

        sub  = self.cart.subtotal()
        disc = self.cart.discount_amount()
        tax  = self.cart.tax()
        tot  = self.cart.total()

        self._txt(frame, "  Subtotal:",        px + 8, cursor + 14, color=self.C_WHITE)
        self._txt(frame, f"{sym}{sub:>8.2f}",  px + pw - 90, cursor + 14, color=self.C_WHITE)
        cursor += 22

        if disc > 0:
            dc_lbl = f"  Disc ({self.cart.discount_code}):"
            self._txt(frame, dc_lbl,                  px + 8, cursor + 14, color=self.C_YELLOW)
            self._txt(frame, f"-{sym}{disc:.2f}",     px + pw - 90, cursor + 14, color=self.C_YELLOW)
            cursor += 22

        self._txt(frame, f"  Tax ({int(self.cfg['tax_rate']*100)}%):",
                  px + 8, cursor + 14, color=self.C_GREY)
        self._txt(frame, f"{sym}{tax:.2f}",           px + pw - 90, cursor + 14, color=self.C_GREY)
        cursor += 22

        cv2.line(frame, (px + 8, cursor), (px + pw - 8, cursor), self.C_BORDER, 1)
        cursor += 14

        self._txt(frame, "  TOTAL:",       px + 8, cursor + 26,
                  self.F1, 0.75, self.C_TITLE, 2)
        self._txt(frame, f"{sym}{tot:>7.2f}", px + pw - 100, cursor + 26,
                  self.F1, 0.75, self.C_GREEN, 2)
        cursor += 44

        elapsed   = int(time.time() - self.cart.session_start)
        m, s      = divmod(elapsed, 60)
        total_qty = self.cart.total_qty
        self._txt(frame,
                  f"  {total_qty} item{'s' if total_qty != 1 else ''}  |  {m:02d}:{s:02d}",
                  px + 8, cursor + 14, color=self.C_GREY, scale=0.42)

    # ── key guide panel (bottom-left) ────────────
    def _key_guide(self, frame):
        fh, fw = frame.shape[:2]
        gw, gh = self.GUIDE_W, self.GUIDE_H
        gx = 8
        gy = fh - gh - 8

        self._alpha_rect(frame, gx, gy, gx + gw, gy + gh, self.C_BG, 0.88)
        cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), self.C_GREY, 1)

        self._txt(frame, " KEYBOARD GUIDE", gx + 6, gy + 18,
                  self.F2, 0.46, self.C_TITLE)
        cv2.line(frame, (gx + 6, gy + 24), (gx + gw - 6, gy + 24), self.C_GREY, 1)

        keys = [
            ("[Q]/ESC", "Quit + Final Bill"),
            ("[P]",     "Pause / Resume"),
            ("[R]",     "Undo Last Item"),
            ("[C]",     "Clear Cart"),
            ("[B]",     "Show Bill Now"),
            ("[D]",     "Discount Code"),
            ("[S]",     "Screenshot"),
            ("[F]",     "Toggle Fullscreen"),
            ("[+][-]",  "Adj. Confidence"),
        ]
        cy = gy + 42
        for key, desc in keys:
            self._txt(frame, key,  gx + 8,  cy, color=self.C_YELLOW, scale=0.41)
            self._txt(frame, desc, gx + 75, cy, color=self.C_WHITE,  scale=0.40)
            cy += 23

    # ── status bar (top-left) ────────────────────
    def _status_bar(self, frame, fps, det_ms, paused, conf):
        self._alpha_rect(frame, 8, 8, 320, 58, self.C_BG, 0.80)
        cv2.rectangle(frame, (8, 8), (320, 58), self.C_GREY, 1)

        sc     = self.C_ORANGE if paused else self.C_GREEN
        status = "PAUSED" if paused else "* LIVE"
        self._txt(frame, status, 16, 32, self.F1, 0.65, sc, 2)
        self._txt(frame,
                  f"FPS:{fps:4.1f}  Det:{det_ms:3.0f}ms  Conf:{conf:.0%}",
                  16, 52, scale=0.40, color=self.C_GREY)

    # ── unknown-item banner ──────────────────────
    def _unknown_banner(self, frame):
        if not self._unknown_labels or time.time() > self._unknown_expire:
            return
        fh, fw = frame.shape[:2]
        bx, by = 8, 70
        bw     = fw - self.CART_W - 28
        bh     = 64
        self._alpha_rect(frame, bx, by, bx + bw, by + bh, (0, 0, 160), 0.88)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (60, 60, 240), 2)
        self._txt(frame, "NOT IN STORE:", bx + 12, by + 24,
                  self.F1, 0.65, (255, 255, 255), 2)
        labels_str = ", ".join(self._unknown_labels[:5])
        self._txt(frame, f"  {labels_str}",
                  bx + 12, by + 52, scale=0.50, color=(180, 180, 255))

    # ── toast notifications ──────────────────────
    def _notifications(self, frame):
        now = time.time()
        self._notif = [(t, e, c) for t, e, c in self._notif if e > now]
        fh, fw = frame.shape[:2]
        cx = (fw - self.CART_W) // 2
        cy = 150
        for text, expire, color in self._notif[-4:]:
            bx = cx - 170
            bw = 340
            self._alpha_rect(frame, bx, cy, bx + bw, cy + 38, self.C_BG, 0.78)
            self._txt(frame, text, bx + 12, cy + 27, self.F1, 0.65, color, 2)
            cy += 46

    # ── animated scan ring ──────────────────────
    def _scan_ring(self, frame, paused):
        fh, fw = frame.shape[:2]
        cx = fw - self.CART_W - 55
        cy = 55
        self._scan_angle = (self._scan_angle + 5) % 360
        col = self.C_GREY if paused else self.C_BORDER
        cv2.ellipse(frame, (cx, cy), (32, 32),
                    self._scan_angle, 0, 260, col, 2, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy), (32, 32),
                    self._scan_angle + 150, 0, 100, self.C_GREEN, 2, cv2.LINE_AA)
        self._txt(frame, "AI", cx - 10, cy + 7, self.F1, 0.52, self.C_TITLE, 2)

    # ── paused overlay ───────────────────────────
    def _paused_overlay(self, frame):
        fh, fw = frame.shape[:2]
        cx = (fw - self.CART_W) // 2
        cy = fh // 2
        self._alpha_rect(frame, cx - 140, cy - 32, cx + 140, cy + 32, (0, 0, 0), 0.72)
        self._txt(frame, "   PAUSED   ", cx - 110, cy + 16,
                  self.F1, 1.1, self.C_ORANGE, 3)

    # ── main render ──────────────────────────────
    def render(self, frame, fps, det_ms, paused, conf):
        try:
            self._cart_panel(frame)
        except Exception as e:
            log.debug(f"cart panel err: {e}")
        try:
            self._key_guide(frame)
        except Exception as e:
            log.debug(f"key guide err: {e}")
        try:
            self._status_bar(frame, fps, det_ms, paused, conf)
        except Exception as e:
            log.debug(f"status bar err: {e}")
        try:
            self._unknown_banner(frame)
        except Exception as e:
            log.debug(f"unknown banner err: {e}")
        try:
            self._scan_ring(frame, paused)
        except Exception as e:
            log.debug(f"scan ring err: {e}")
        try:
            self._notifications(frame)
        except Exception as e:
            log.debug(f"notification err: {e}")
        if paused:
            try:
                self._paused_overlay(frame)
            except Exception as e:
                log.debug(f"paused overlay err: {e}")


# ─────────────────────────────────────────────────────────────
# RECEIPT
# ─────────────────────────────────────────────────────────────
def generate_receipt(cart: Cart, cfg: dict) -> str:
    sym  = cfg["currency_symbol"]
    W    = 46
    now  = datetime.now()
    lines = [
        "=" * W,
        "       SMART CART PRO — RECEIPT",
        f"   {now:%Y-%m-%d   %H:%M:%S}",
        "=" * W,
    ]
    for lbl, qty in cart.snapshot().items():
        p   = cart.products[lbl]["price"]
        cat = cart.products[lbl].get("category", "")
        lines.append(
            f"  {lbl:<20} {qty:>2}x {sym}{p:>6.2f}  {sym}{p*qty:>7.2f}  [{cat}]")

    sub  = cart.subtotal()
    disc = cart.discount_amount()
    tax  = cart.tax()
    tot  = cart.total()
    lines += [
        "-" * W,
        f"  {'Subtotal':<34} {sym}{sub:>7.2f}",
    ]
    if disc:
        lines.append(
            f"  {'Discount ('+cart.discount_code+')':<34}-{sym}{disc:>7.2f}")
    lines += [
        f"  {'Tax ('+str(int(cfg['tax_rate']*100))+'%)':<34} {sym}{tax:>7.2f}",
        "=" * W,
        f"  {'TOTAL':<34} {sym}{tot:>7.2f}",
        "=" * W,
        "     Thank you for shopping with us!",
        "=" * W,
    ]
    return "\n".join(lines)


def save_receipt(receipt_text: str, cart: Cart, cfg: dict) -> Path:
    d  = Path(cfg.get("receipt_dir", "receipts"))
    d.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    txt = d / f"receipt_{ts}.txt"
    txt.write_text(receipt_text, encoding="utf-8")

    csv_path = d / f"receipt_{ts}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Item", "Category", "Qty", "Unit Price", "Total"])
        for lbl, qty in cart.snapshot().items():
            p = cart.products[lbl]["price"]
            w.writerow([lbl, cart.products[lbl].get("category", ""), qty, p, p * qty])
        w.writerow([])
        w.writerow(["Subtotal", "", "", "", f"{cart.subtotal():.2f}"])
        w.writerow(["Discount", cart.discount_code, "", "", f"-{cart.discount_amount():.2f}"])
        w.writerow(["Tax", f"{cfg['tax_rate']*100:.0f}%", "", "", f"{cart.tax():.2f}"])
        w.writerow(["TOTAL", "", "", "", f"{cart.total():.2f}"])

    json_path = d / f"session_{ts}.json"
    json_path.write_text(json.dumps({
        "timestamp": ts,
        "items":     cart.snapshot(),
        "subtotal":  cart.subtotal(),
        "discount":  cart.discount_amount(),
        "tax":       cart.tax(),
        "total":     cart.total(),
    }, indent=2), encoding="utf-8")

    log.info(f"Receipt saved -> {txt}")
    return txt


def show_bill_cv(cart: Cart, cfg: dict):
    """Render the receipt in an OpenCV window — no tkinter required."""
    receipt = generate_receipt(cart, cfg)
    save_receipt(receipt, cart, cfg)
    play_sound("bill")
    print("\n" + receipt + "\n")

    lines = receipt.split("\n")
    lh    = 26
    W_img = 640
    H_img = max(420, len(lines) * lh + 80)
    img   = np.zeros((H_img, W_img, 3), dtype=np.uint8)
    img[:] = (14, 14, 22)
    cv2.rectangle(img, (10, 10), (W_img - 10, H_img - 10), (0, 210, 210), 1)
    cv2.putText(img, "FINAL RECEIPT", (W_img // 2 - 115, 38),
                cv2.FONT_HERSHEY_DUPLEX, 0.95, (0, 245, 245), 2, cv2.LINE_AA)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (18, 62 + i * lh),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1,
                    cv2.LINE_AA)
    cv2.putText(img, "Press any key to close",
                (W_img // 2 - 110, H_img - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 110, 120), 1)

    cv2.namedWindow("Receipt", cv2.WINDOW_NORMAL)
    cv2.imshow("Receipt", img)
    cv2.waitKey(0)
    cv2.destroyWindow("Receipt")


# ─────────────────────────────────────────────────────────────
# DUPLICATE CONFIRMATION POPUP — pure OpenCV, blocks main loop
# ─────────────────────────────────────────────────────────────
def confirm_duplicate_cv(label: str, qty: int, price: float, sym: str) -> bool:
    """
    Renders a YES / NO confirmation dialog in its own OpenCV window.
    Blocks until the user presses Y/N/Enter/Escape or clicks a button area.
    Returns True = add again, False = skip.
    """
    W, H   = 560, 260
    YES_BOX = (60,  180, 220, 230)   # x1,y1,x2,y2
    NO_BOX  = (320, 180, 480, 230)
    WIN     = "Confirm Item"

    F1 = cv2.FONT_HERSHEY_DUPLEX
    F2 = cv2.FONT_HERSHEY_SIMPLEX
    C_BG     = (14, 14, 22)
    C_BORDER = (0, 210, 210)
    C_TITLE  = (0, 245, 245)
    C_WHITE  = (220, 220, 220)
    C_GREEN  = (40, 210, 70)
    C_RED    = (50, 50, 220)
    C_GREY   = (100, 100, 110)

    hover_yes = False
    hover_no  = False
    result    = None

    def _in_box(mx, my, box):
        return box[0] <= mx <= box[2] and box[1] <= my <= box[3]

    def _draw(hy, hn):
        img = np.zeros((H, W, 3), dtype=np.uint8)
        img[:] = C_BG

        # Outer border
        cv2.rectangle(img, (8, 8), (W - 8, H - 8), C_BORDER, 2)

        # Warning icon strip
        cv2.rectangle(img, (8, 8), (W - 8, 52), (30, 100, 100), -1)
        cv2.putText(img, "  DUPLICATE ITEM DETECTED",
                    (18, 40), F1, 0.68, (10, 10, 10), 2, cv2.LINE_AA)

        # Item info
        cv2.putText(img,
                    f'"{label}"  is already in your cart  (x{qty})',
                    (26, 90), F2, 0.56, C_WHITE, 1, cv2.LINE_AA)
        cv2.putText(img,
                    f'Unit price: {sym}{price:.2f}   |   Current total: {sym}{price*qty:.2f}',
                    (26, 120), F2, 0.48, C_GREY, 1, cv2.LINE_AA)
        cv2.putText(img,
                    "Add another one?",
                    (26, 158), F1, 0.60, C_TITLE, 1, cv2.LINE_AA)

        # YES button
        yes_col = (20, 170, 50) if not hy else (40, 230, 80)
        cv2.rectangle(img, (YES_BOX[0], YES_BOX[1]),
                      (YES_BOX[2], YES_BOX[3]), yes_col, -1)
        cv2.rectangle(img, (YES_BOX[0], YES_BOX[1]),
                      (YES_BOX[2], YES_BOX[3]), C_GREEN, 1)
        cv2.putText(img, "YES  [Y]",
                    (YES_BOX[0] + 22, YES_BOX[1] + 34),
                    F1, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        # NO button
        no_col = (40, 40, 160) if not hn else (70, 70, 220)
        cv2.rectangle(img, (NO_BOX[0], NO_BOX[1]),
                      (NO_BOX[2], NO_BOX[3]), no_col, -1)
        cv2.rectangle(img, (NO_BOX[0], NO_BOX[1]),
                      (NO_BOX[2], NO_BOX[3]), C_RED, 1)
        cv2.putText(img, "NO  [N/Esc]",
                    (NO_BOX[0] + 12, NO_BOX[1] + 34),
                    F1, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        # Hint
        cv2.putText(img, "Y = add   N / ESC = skip",
                    (W // 2 - 100, H - 14),
                    F2, 0.40, C_GREY, 1, cv2.LINE_AA)
        return img

    def _mouse(event, mx, my, flags, param):
        nonlocal hover_yes, hover_no, result
        hover_yes = _in_box(mx, my, YES_BOX)
        hover_no  = _in_box(mx, my, NO_BOX)
        if event == cv2.EVENT_LBUTTONDOWN:
            if hover_yes:
                result = True
            elif hover_no:
                result = False

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, W, H)
    cv2.setMouseCallback(WIN, _mouse)

    while result is None:
        cv2.imshow(WIN, _draw(hover_yes, hover_no))
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("y"), ord("Y"), 13):   # Y or Enter
            result = True
        elif k in (ord("n"), ord("N"), 27): # N or ESC
            result = False

    cv2.destroyWindow(WIN)
    return result


# ─────────────────────────────────────────────────────────────
# DISCOUNT INPUT — pure OpenCV
# ─────────────────────────────────────────────────────────────
def get_discount_code_cv(cart: Cart):
    W, H  = 500, 185
    code  = ""

    while True:
        img   = np.zeros((H, W, 3), dtype=np.uint8)
        img[:] = (14, 14, 22)
        cv2.rectangle(img, (10, 10), (W - 10, H - 10), (0, 210, 210), 1)
        cv2.putText(img, "Enter Discount Code",
                    (30, 50), cv2.FONT_HERSHEY_DUPLEX, 0.82, (0, 245, 245), 2)
        cv2.rectangle(img, (30, 70), (W - 30, 112), (40, 40, 60), -1)
        cv2.rectangle(img, (30, 70), (W - 30, 112), (0, 210, 210), 1)
        cv2.putText(img, code + "|", (40, 103),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2)
        cv2.putText(img, "ENTER=confirm   ESC=cancel",
                    (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 110, 120), 1)

        cv2.imshow("Discount", img)
        k = cv2.waitKey(50) & 0xFF
        if k == 13:    # Enter
            cv2.destroyWindow("Discount")
            if code:
                ok = cart.apply_discount(code)
                return ok, code
            return False, ""
        elif k == 27:  # ESC
            cv2.destroyWindow("Discount")
            return False, ""
        elif k in (8, 127):  # Backspace
            code = code[:-1]
        elif 32 <= k < 127:
            code += chr(k).upper()


# ─────────────────────────────────────────────────────────────
# CAMERA MANAGER
# ─────────────────────────────────────────────────────────────
class CameraManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.cap = None

    def open(self) -> bool:
        idx = self.cfg["camera_index"]
        for backend in [cv2.CAP_DSHOW, cv2.CAP_V4L2, cv2.CAP_ANY]:
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.cfg["frame_width"])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg["frame_height"])
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    self.cap = cap
                    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    log.info(f"Camera {idx} opened @ {aw}x{ah}")
                    return True
                cap.release()
            except Exception as e:
                log.debug(f"Backend {backend} failed: {e}")
        log.error(f"Cannot open camera {idx}")
        return False

    def read(self):
        if self.cap is None:
            return False, None
        try:
            return self.cap.read()
        except Exception as e:
            log.error(f"Camera read error: {e}")
            return False, None

    def release(self):
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Smart Cart Pro v3")
    parser.add_argument("--config",     default="config.yaml")
    parser.add_argument("--camera",     type=int, default=None)
    parser.add_argument("--model",      default=None)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--conf",       type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.camera is not None: cfg["camera_index"] = args.camera
    if args.model:              cfg["model"]        = args.model
    if args.fullscreen:         cfg["fullscreen"]   = True
    if args.conf is not None:   cfg["confidence"]   = args.conf

    log.info(f"Loading model: {cfg['model']}")
    try:
        model = YOLO(cfg["model"])
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        model.predict(dummy, verbose=False, conf=0.9)
        log.info("Model ready")
    except Exception as e:
        log.error(f"Model load error: {e}")
        return

    cart   = Cart(cfg)
    engine = DetectionEngine(cfg, cart)
    hud    = HUD(cfg, cart)
    camera = CameraManager(cfg)

    if not camera.open():
        return

    WIN = "Smart Cart Pro"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, cfg["frame_width"], cfg["frame_height"])
    if cfg["fullscreen"]:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    paused      = False
    conf        = float(cfg["confidence"])
    fps_hist    = []
    det_ms      = 0.0
    reconnects  = 0
    last_t      = time.time()

    log.info("Q=Quit  P=Pause  R=Undo  C=Clear  B=Bill  D=Discount  S=Screenshot  F=Fullscreen  +/-=Confidence")

    while True:
        ret, frame = camera.read()
        if not ret or frame is None:
            reconnects += 1
            if reconnects > 15:
                log.warning("Reconnecting camera...")
                camera.release()
                time.sleep(0.5)
                if not camera.open():
                    break
                reconnects = 0
            time.sleep(0.03)
            continue
        reconnects = 0

        # FPS tracking
        now = time.time()
        fps_hist.append(1.0 / max(now - last_t, 1e-6))
        fps_hist = fps_hist[-30:]
        fps      = sum(fps_hist) / len(fps_hist)
        last_t   = now

        # Detection
        if not paused:
            try:
                t0      = time.time()
                results = model.predict(
                    frame,
                    conf    = conf,
                    iou     = cfg["iou"],
                    verbose = False,
                )
                det_ms = (time.time() - t0) * 1000

                detected: list = []
                if results and results[0].boxes is not None:
                    for cls_idx in results[0].boxes.cls.tolist():
                        detected.append(results[0].names[int(cls_idx)])

                added = engine.process(detected)
                for a in added:
                    hud.flash_ok(a)
                    hud.notify(f"+  {a}  added to cart!", hud.C_GREEN)

                # ── Duplicate confirmation popup ────────────────
                if engine.pending_confirm:
                    dup_label = engine.pending_confirm
                    dup_qty   = cart.qty_of(dup_label)
                    dup_price = cart.products[dup_label]["price"]
                    sym       = cfg["currency_symbol"]

                    # Show popup — blocks main loop until answered
                    confirmed = confirm_duplicate_cv(
                        dup_label, dup_qty, dup_price, sym)

                    result_label = engine.confirm_duplicate(dup_label, confirmed)
                    if result_label:
                        hud.flash_ok(result_label)
                        hud.notify(f"+  {result_label}  added again!", hud.C_GREEN)
                    else:
                        hud.notify(f"Skipped: {dup_label}", hud.C_YELLOW)

                hud.set_unknown(engine.unknown_this_frame)
                if engine.unknown_this_frame:
                    play_sound("unknown")

                # Draw bounding boxes on frame
                try:
                    frame = results[0].plot(conf=True, labels=True, line_width=2)
                except Exception:
                    pass

            except Exception as e:
                log.error(f"Detection error: {e}")

        # Render HUD
        hud.render(frame, fps, det_ms, paused, conf)
        cv2.imshow(WIN, frame)

        # Keys
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break

        elif key == ord("p"):
            paused = not paused
            if paused:
                engine.reset()
            hud.notify("PAUSED" if paused else "RESUMED",
                       hud.C_ORANGE if paused else hud.C_GREEN)

        elif key == ord("r"):
            item = cart.remove_last()
            hud.notify(
                f"Removed: {item}" if item else "Nothing to undo",
                hud.C_YELLOW if item else hud.C_GREY)

        elif key == ord("c"):
            cart.clear()
            engine.reset()
            hud.notify("Cart cleared", hud.C_YELLOW)

        elif key == ord("b"):
            show_bill_cv(cart, cfg)

        elif key == ord("d"):
            ok, code = get_discount_code_cv(cart)
            if ok:
                hud.notify(f"Discount {code} applied!", hud.C_GREEN)
            elif code:
                hud.notify(f"Invalid code: {code}", hud.C_RED)

        elif key == ord("s"):
            sdir = Path(cfg.get("screenshot_dir", "screenshots"))
            sdir.mkdir(exist_ok=True)
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = sdir / f"screenshot_{ts}.jpg"
            cv2.imwrite(str(path), frame)
            hud.notify("Screenshot saved", hud.C_BORDER)
            log.info(f"Screenshot -> {path}")

        elif key == ord("f"):
            cur = cv2.getWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN)
            nxt = (cv2.WINDOW_FULLSCREEN
                   if cur != cv2.WINDOW_FULLSCREEN
                   else cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, nxt)

        elif key in (ord("+"), ord("=")):
            conf = min(0.95, round(conf + 0.05, 2))
            cfg["confidence"] = conf
            hud.notify(f"Confidence: {conf:.0%}", hud.C_BORDER)

        elif key == ord("-"):
            conf = max(0.10, round(conf - 0.05, 2))
            cfg["confidence"] = conf
            hud.notify(f"Confidence: {conf:.0%}", hud.C_BORDER)

    # Shutdown
    camera.release()
    cv2.destroyAllWindows()
    if cart.total_qty > 0:
        show_bill_cv(cart, cfg)
    log.info("Session ended.")


if __name__ == "__main__":
    main()