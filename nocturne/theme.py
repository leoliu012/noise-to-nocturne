"""Look of the GUI: one dark, warm theme for both views, and the CSS on top of it.

The app is always dark (the light-mode values are copied from the dark ones), because the device view is
meant to look like a piece of hardware and the spectrograms read best on black.
"""

from __future__ import annotations

import gradio as gr

INK = gr.themes.Color(  # warm charcoal, from paper white down to near black
    c50="#f4f2ee", c100="#e8e5df", c200="#d2cec6", c300="#b0aba2", c400="#8d887f", c500="#6d6963",
    c600="#4f4c48", c700="#393734", c800="#272624", c900="#1b1a19", c950="#121211", name="ink")
BRASS = gr.themes.Color(  # the one accent: warm lamp light
    c50="#fdf7ea", c100="#f8eacb", c200="#f1d597", c300="#e9bf63", c400="#e0a940", c500="#cc9027",
    c600="#a8741d", c700="#82591b", c800="#66461a", c900="#533a18", c950="#2e1f0a", name="brass")

SANS = ["-apple-system", "BlinkMacSystemFont", "Segoe UI", "Helvetica Neue", "Arial", "sans-serif"]
MONO = ["SF Mono", "Menlo", "Consolas", "monospace"]

IVORY = "#ece8e1"
PAGE = "#0c0c0b"
CARD = "#151514"
LINE = "#272523"
MUTED = "#8d887f"

_OVERRIDES = dict(
    body_background_fill=PAGE, body_text_color=IVORY, body_text_color_subdued=MUTED,
    background_fill_primary=CARD, background_fill_secondary="#111110",
    block_background_fill=CARD, block_border_color=LINE, block_border_width="1px", block_radius="16px",
    block_shadow="none", block_padding="14px 16px",
    block_label_background_fill="transparent", block_label_border_width="0px", block_label_text_color=MUTED,
    block_label_text_size="12.5px", block_label_text_weight="500", block_label_padding="2px 0",
    block_title_background_fill="transparent", block_title_border_width="0px", block_title_text_color=MUTED,
    block_title_text_size="12.5px", block_title_text_weight="500", block_title_padding="0",
    block_info_text_color=MUTED, block_info_text_size="12.5px",
    border_color_primary=LINE, border_color_accent="*secondary_400",
    panel_background_fill=CARD, panel_border_color=LINE,
    input_background_fill="#0f0f0e", input_background_fill_focus="#0f0f0e", input_border_color=LINE,
    input_border_color_focus="*secondary_500", input_radius="10px", input_shadow="none",
    input_shadow_focus="none", input_placeholder_color="#5d5a55",
    button_large_radius="999px", button_medium_radius="999px", button_small_radius="999px",
    button_large_text_weight="600", button_medium_text_weight="500", button_small_text_weight="500",
    button_primary_background_fill=IVORY, button_primary_background_fill_hover="#ffffff",
    button_primary_text_color="#141312", button_primary_text_color_hover="#141312",
    button_primary_border_color=IVORY, button_primary_border_color_hover="#ffffff",
    button_primary_shadow="none", button_primary_shadow_hover="none",
    button_secondary_background_fill="transparent", button_secondary_background_fill_hover="#1e1d1b",
    button_secondary_text_color=IVORY, button_secondary_text_color_hover=IVORY,
    button_secondary_border_color="#3a3835", button_secondary_border_color_hover="#57534d",
    button_secondary_shadow="none", button_secondary_shadow_hover="none",
    button_cancel_background_fill="transparent", button_cancel_background_fill_hover="#2a1614",
    button_cancel_text_color="#ff8a7a", button_cancel_text_color_hover="#ffb0a4",
    button_cancel_border_color="#6b2c25", button_cancel_border_color_hover="#9a3d33",
    button_border_width="1px", button_transform_active="scale(0.98)",
    checkbox_background_color="#0f0f0e", checkbox_border_color="#4a4743", checkbox_border_radius="5px",
    checkbox_background_color_selected="*secondary_400", checkbox_border_color_selected="*secondary_400",
    checkbox_label_background_fill="transparent", checkbox_label_background_fill_hover="#1e1d1b",
    checkbox_label_background_fill_selected="#1e1d1b", checkbox_label_border_color=LINE,
    checkbox_label_border_color_selected="*secondary_500", checkbox_label_border_width="1px",
    checkbox_label_text_color=IVORY, checkbox_label_text_color_selected=IVORY, checkbox_label_shadow="none",
    slider_color="*secondary_400", color_accent="*secondary_400", color_accent_soft="#2a2214",
    loader_color="*secondary_400", link_text_color="*secondary_300", link_text_color_hover="*secondary_200",
    table_border_color=LINE, table_even_background_fill=CARD, table_odd_background_fill="#121211",
    accordion_text_color=IVORY, code_background_fill="#1b1a19", shadow_drop="none", shadow_drop_lg="none",
    layout_gap="14px", form_gap_width="0px",
)


def make_theme() -> gr.themes.Base:
    theme = gr.themes.Base(primary_hue=BRASS, secondary_hue=BRASS, neutral_hue=INK,
                           font=SANS, font_mono=MONO, radius_size=gr.themes.sizes.radius_lg)
    for name in list(vars(theme)):
        dark = getattr(theme, name + "_dark", None)
        if not name.endswith("_dark") and isinstance(dark, str):
            setattr(theme, name, dark)     # always dark, whatever the computer's setting
    dark = {k + "_dark": v for k, v in _OVERRIDES.items() if hasattr(theme, k + "_dark")}
    theme.set(**_OVERRIDES, **dark)
    return theme


FORCE_DARK_JS = ("() => { document.body.classList.add('dark'); "
                 "if (new URLSearchParams(location.search).has('studio')) document.body.classList.add('nn-studio-mode'); }")

CSS = """
.gradio-container footer {display: none !important;}
body:not(.nn-studio-mode) #nn-studio-view, body.nn-studio-mode #nn-device-view {display: none !important;}
.gradio-container {max-width: 100% !important; padding: 0 !important; background: #0c0c0b;}
body {background: #0c0c0b;}

/* ---------------------------------------------------------------- Studio */
#nn-studio-view {max-width: 1180px; margin: 0 auto; padding: 22px 28px 56px; gap: 18px;}
.nn-topbar {align-items: center !important; gap: 12px; padding-bottom: 6px; border-bottom: 1px solid #272523;}
.nn-title {display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap;}
.nn-title .mark {font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
  font-size: 24px; color: #ece8e1; letter-spacing: .01em;}
.nn-title .sub {font-size: 13px; color: #8d887f;}
.nn-model {font-size: 12.5px; color: #8d887f; display: inline-flex; align-items: center; gap: 7px;}
.nn-model i {width: 7px; height: 7px; border-radius: 50%; background: #5fd38d; box-shadow: 0 0 8px #5fd38d88;}
.nn-model.demo i {background: #e0a940; box-shadow: 0 0 8px #e0a94088;}
.nn-model.demo {color: #e9bf63;}
#nn-back {max-width: 190px;}

.nn-card-title {font-size: 15px; font-weight: 600; color: #ece8e1; margin: 2px 0 2px;}
.nn-hint {font-size: 12.5px; color: #8d887f; margin: 2px 2px 0; line-height: 1.5;}
.nn-ends {display: flex; justify-content: space-between; font-size: 12px; color: #8d887f; margin: -8px 4px 0;}
.nn-readout {font-size: 14px; line-height: 1.5; color: #ece8e1; padding: 10px 2px 2px; min-height: 44px;}
.nn-readout small {display: block; color: #6d6963; font-size: 12px; margin-top: 3px;
  font-variant-numeric: tabular-nums;}
#nn-go {font-size: 15.5px; min-height: 46px;}
.nn-status {font-size: 13.5px; color: #ece8e1; min-height: 20px; padding: 2px 2px 0;}
.nn-status small {color: #6d6963; margin-left: 8px; font-size: 12px;}
.nn-status.idle {color: #8d887f;}
.nn-progress {height: 3px; border-radius: 2px; background: #272523; margin-top: 9px; overflow: hidden;}
.nn-progress span {display: block; height: 100%; background: #e0a940; transition: width .25s ease;}
.nn-mel img {border-radius: 10px; width: 100% !important; height: 100% !important; object-fit: fill !important;}
.nn-mel .image-container button, .nn-mel .image-frame {width: 100% !important;}

.nn-stats {display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); gap: 10px;}
.nn-stats div {background: #121211; border: 1px solid #272523; border-radius: 12px; padding: 9px 12px;}
.nn-stats span {display: block; font-size: 11.5px; color: #8d887f; letter-spacing: .02em;}
.nn-stats b {display: block; font-size: 16px; font-weight: 600; color: #ece8e1; margin-top: 2px;
  font-variant-numeric: tabular-nums; overflow-wrap: anywhere;}
.nn-saved {font-size: 12px; color: #6d6963; margin: 10px 2px 0; overflow-wrap: anywhere;}
.nn-more {margin-top: 8px; font-size: 12.5px; color: #8d887f;}
.nn-more summary {cursor: pointer; color: #8d887f;}
.nn-more table {border-collapse: collapse; margin-top: 6px; background: none !important; border: 0 !important;}
.nn-more tr, .nn-more td {border: 0 !important; background: none !important;}
.nn-more td {padding: 3px 18px 3px 0; color: #b0aba2;}
.nn-more td:first-child {color: #6d6963;}
.nn-note {padding: 9px 12px; border-radius: 12px; font-size: 13px; margin-bottom: 10px; color: #f1d597;
  background: #241c0e; border: 1px solid #5a4318;}
.nn-about {max-width: 720px; font-size: 14.5px; line-height: 1.65;}
.nn-about h3 {font-size: 16px; margin: 18px 0 6px;}

/* ---------------------------------------------------------------- Device */
/* The window is the front panel of one machine: a screen in a bezel, a big button inside a round
   speaker grille with an LED ring, a fader, two keys, the Recent and Play / Pause dials and slide switches. */
#nn-device-view {padding: 0 !important; gap: 0 !important;}
.dv {position: fixed; inset: 0; z-index: 40; overflow: auto; overscroll-behavior: none; background: #0b0a09;
  color: #e9e3d8; user-select: none; -webkit-user-select: none; -webkit-tap-highlight-color: transparent;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  --mono: "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
  --amber: #ffb547; --cream: #f3e9d6; --silk: #b3ac9f;
  --lc: #ffb547; --lcg: rgba(255,170,60,.45);}
.dv[data-state=waiting] {--lc: #6fe39a; --lcg: rgba(90,220,140,.4);}
.dv[data-state=listening] {--lc: #ff6b57; --lcg: rgba(255,90,70,.45);}
.dv[data-state=playing] {--lc: #ffe0a3; --lcg: rgba(255,215,150,.4);}

/* chassis */
.dv-panel {--voice: clamp(300px, 29vw, 440px); position: relative; box-sizing: border-box; min-height: 100%;
  display: grid; grid-template-columns: minmax(0, 1fr) var(--voice);
  grid-template-rows: auto minmax(240px, 1fr) auto auto;
  grid-template-areas: "top top" "display voice" "deck voice" "bottom bottom";
  gap: clamp(14px, 2.1vh, 24px) clamp(20px, 2.6vw, 40px);
  padding: clamp(24px, 3.4vh, 38px) clamp(30px, 3.4vw, 52px) clamp(20px, 3vh, 32px);
  background-color: #23211f;
  background-image:
    url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='180' height='180'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 .05 0'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>"),
    radial-gradient(ellipse 80% 60% at 35% -10%, rgba(255,236,205,.08), transparent 60%),
    linear-gradient(180deg, #2c2a27 0%, #242220 48%, #1c1b19 100%);}
.dv-panel::before {content: ""; position: absolute; inset: 10px; border-radius: 22px; pointer-events: none;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.07), inset 0 -1px 0 rgba(0,0,0,.55), 0 0 0 1px rgba(0,0,0,.4);}
.dv-screw {position: absolute; width: 11px; height: 11px; border-radius: 50%; z-index: 1;
  background: radial-gradient(circle at 35% 30%, #7d786f, #3c3934 62%, #26241f);
  box-shadow: inset 0 0 0 1px rgba(0,0,0,.45), 0 1px 0 rgba(255,255,255,.07);}
.dv-screw::after {content: ""; position: absolute; left: 2px; right: 2px; top: 50%; height: 1.6px; margin-top: -.8px;
  border-radius: 1px; background: #1a1917; transform: rotate(var(--r, 30deg));}
.dv-screw.tl {top: 20px; left: 20px; --r: 38deg;}
.dv-screw.tr {top: 20px; right: 20px; --r: -22deg;}
.dv-screw.bl {bottom: 20px; left: 20px; --r: 74deg;}
.dv-screw.br {bottom: 20px; right: 20px; --r: 12deg;}

/* printed labels */
.dv-silk {font-size: 9.5px; font-weight: 700; letter-spacing: .2em; text-transform: uppercase; color: var(--silk);
  text-shadow: 0 1px 0 rgba(0,0,0,.6); white-space: nowrap; line-height: 1.5;}
.dv-silk-dim {color: #7d776e; font-size: 8.5px;}
.dv-silk-lg {font-size: 11px; color: #cfc8bb;}

/* top strip */
.dv-top {grid-area: top; display: grid; grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr); align-items: center;
  gap: 18px; min-height: 32px;}
.dv-brand {display: flex; align-items: center; gap: 14px; min-width: 0;}
.dv-mark {font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif; font-size: 21px;
  letter-spacing: .02em; color: #e6dfd2; white-space: nowrap;
  text-shadow: 0 -1px 0 rgba(0,0,0,.75), 0 1px 0 rgba(255,255,255,.06);}
.dv-mic {display: flex; align-items: center; gap: 8px; flex: none;}
.dv-mic-holes {width: 22px; height: 11px;
  background: radial-gradient(circle, #050505 1.4px, transparent 1.9px) 0 0 / 5.5px 5.5px;}
.dv-mic-led {width: 6px; height: 6px; border-radius: 50%; background: #2a1715;
  box-shadow: inset 0 1px 1px rgba(0,0,0,.75), 0 1px 0 rgba(255,255,255,.05); transition: background .2s, box-shadow .2s;}
.dv-mic-led.on {background: #ff4d3d; box-shadow: 0 0 6px #ff3b2b, 0 0 12px rgba(255,59,43,.55);}
.dv-top .dv-full {justify-self: end;}

/* keys */
.dv .dv-key {position: relative; appearance: none; -webkit-appearance: none; border: 0; margin: 0; padding: 0;
  cursor: pointer; font: inherit; color: #e6dfd2; border-radius: 12px;
  background: linear-gradient(180deg, #3c3935 0%, #2e2c29 55%, #282624 100%);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.11), inset 0 -2px 0 rgba(0,0,0,.3), 0 4px 0 #121110,
    0 8px 16px rgba(0,0,0,.5);
  transition: transform .07s ease, box-shadow .07s ease, color .2s;}
.dv .dv-key:hover {background: linear-gradient(180deg, #423f3a 0%, #33302d 55%, #2c2a27 100%);}
.dv .dv-key:active, .dv .dv-key.down {transform: translateY(3px);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.06), inset 0 -1px 0 rgba(0,0,0,.3), 0 1px 0 #121110, 0 3px 6px rgba(0,0,0,.5);}
.dv .dv-key:focus-visible {outline: 2px solid var(--amber); outline-offset: 4px;}
.dv .dv-key svg {width: 22px; height: 22px; fill: currentColor; display: block; margin: auto;}
.dv .dv-key-sm {height: 30px; padding: 0 14px; border-radius: 7px; font-size: 9.5px; font-weight: 700;
  letter-spacing: .18em; text-transform: uppercase; color: #cfc8bb; white-space: nowrap;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.1), inset 0 -1px 0 rgba(0,0,0,.3), 0 3px 0 #121110, 0 5px 10px rgba(0,0,0,.45);}
.dv .dv-key-sm:active, .dv .dv-key-sm.down {transform: translateY(2px);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.06), 0 1px 0 #121110, 0 2px 4px rgba(0,0,0,.45); color: #f1d597;}
.dv .dv-big-key {width: 72px; height: 62px;}
.dv .dv-playkey.down, .dv .dv-new.down {color: #ffe3ad;}
.dv .dv-playkey.down svg, .dv .dv-new.down svg {filter: drop-shadow(0 0 5px rgba(255,190,90,.85));}
.dv-keys {--kg: clamp(14px, 1.6vw, 22px); display: flex; align-items: flex-start;}
.dv-keywrap + .dv-keywrap {margin-left: var(--kg);}
/* REGENERATE slides in when the piece on screen has a take; the padding leaves room for the key's shadow */
.dv-keys .dv-regenwrap {overflow: hidden; max-width: 150px; padding: 0 12px 16px;
  margin: 0 -12px -16px calc(var(--kg) - 12px); opacity: 1; visibility: visible;
  transition: max-width .35s ease, padding .35s ease, margin .35s ease, opacity .25s ease, visibility .35s;}
.dv-keys .dv-regenwrap:not(.show) {max-width: 0; padding: 0; margin: 0; opacity: 0; visibility: hidden;}
.dv-keywrap {display: flex; flex-direction: column; align-items: center; gap: 10px;}
.dv-keywrap .dv-silk {text-align: center; margin-top: 4px;}
.dv-led {width: 7px; height: 7px; border-radius: 50%; background: #1d1a17;
  box-shadow: inset 0 1px 1px rgba(0,0,0,.85), 0 1px 0 rgba(255,255,255,.05); transition: background .25s, box-shadow .25s;}
.dv-led.ready {background: #6e4c1c; box-shadow: 0 0 4px rgba(255,170,60,.3);}
.dv-led.on {background: #ffc25a; box-shadow: 0 0 6px #ffae33, 0 0 14px rgba(255,174,51,.55);}
.dv-led.pulse {animation: dv-pulse 1.6s ease-in-out infinite;}
@keyframes dv-pulse {0%, 100% {background: #6e4c1c; box-shadow: 0 0 4px rgba(255,170,60,.3);}
  50% {background: #ffc25a; box-shadow: 0 0 8px #ffae33, 0 0 16px rgba(255,174,51,.5);}}

/* the screen */
.dv-display {grid-area: display; position: relative; min-height: 0; padding: clamp(9px, 1vw, 13px); border-radius: 20px;
  background: linear-gradient(180deg, #121110 0%, #1a1917 100%);
  box-shadow: inset 0 2px 5px rgba(0,0,0,.85), inset 0 -1px 0 rgba(255,255,255,.07), 0 1px 0 rgba(255,255,255,.06);}
.dv-glass {position: relative; height: 100%; box-sizing: border-box; border-radius: 11px; overflow: hidden;
  display: grid; grid-template-rows: auto minmax(0, 1fr) auto auto; gap: clamp(6px, 1.1vh, 12px);
  padding: clamp(12px, 1.6vh, 18px) clamp(14px, 1.6vw, 22px);
  background: radial-gradient(ellipse 110% 90% at 50% 35%, #0e0f10 0%, #070808 65%, #040404 100%);
  box-shadow: inset 0 0 0 1px #000, inset 0 0 50px rgba(0,0,0,.85);}
.dv-glass::after {content: ""; position: absolute; inset: 0; pointer-events: none; z-index: 8; border-radius: inherit;
  background: linear-gradient(158deg, rgba(255,255,255,.07) 0%, rgba(255,255,255,.018) 26%, transparent 42%),
    repeating-linear-gradient(0deg, rgba(255,255,255,.016) 0 1px, transparent 1px 3px);}
.dv-status {display: flex; justify-content: space-between; gap: 12px; min-height: 14px;
  font: 600 11px/1.25 var(--mono); letter-spacing: .14em; text-transform: uppercase;
  color: var(--amber); text-shadow: 0 0 8px rgba(255,170,60,.45);}
.dv[data-state=listening] .dv-status {color: #ff8a78; text-shadow: 0 0 8px rgba(255,100,80,.5);}
.dv[data-state=waiting] .dv-status {color: #7fe6a6; text-shadow: 0 0 8px rgba(100,230,150,.4);}
.dv-view {position: relative; min-height: 0; overflow: hidden;}
.dv-reel {position: absolute; inset: 0; transition: opacity .35s ease;}
.dv-slide {position: absolute; top: 0; bottom: 0; left: 10%; width: 80%; border-radius: 6px; overflow: hidden;
  background: #000; box-shadow: 0 0 0 1px rgba(255,255,255,.06), 0 8px 24px rgba(0,0,0,.6);
  transition: transform .55s cubic-bezier(.2,.85,.25,1), opacity .45s ease; will-change: transform;}
.dv-slide img {width: 100%; height: 100%; object-fit: fill; display: block;}
.dv-slide-cap {position: absolute; left: 0; right: 0; top: 0; display: flex; justify-content: space-between; gap: 10px;
  padding: 7px 10px 16px; background: linear-gradient(rgba(0,0,0,.72), transparent);
  font: 600 10px/1.2 var(--mono); letter-spacing: .1em; text-transform: uppercase; color: #f0c372;
  text-shadow: 0 0 6px rgba(255,170,60,.35);}
.dv-slide-cap b {font-weight: 600;}
.dv-slide-cap small {font: inherit; color: #a8834a;}
.dv-frame {position: absolute; top: 0; bottom: 0; left: 10%; width: 80%; pointer-events: none; z-index: 30;}
.dv-head {position: absolute; top: 0; bottom: 0; left: 0; width: 2px; background: #fff3d6; opacity: 0;
  box-shadow: 0 0 10px rgba(255,220,160,.9);}
.dv-head.on {opacity: 1;}
.dv-live {position: absolute; inset: 0; z-index: 40; opacity: 0; pointer-events: none; transition: opacity .3s ease;}
.dv-live canvas {position: absolute; inset: 0; width: 100%; height: 100%;}
.dv-live img {position: absolute; inset: 0; width: 100%; height: 100%; object-fit: fill; border-radius: 6px;
  opacity: 0; transition: opacity .3s ease;}
.dv-live img.on {opacity: 1;}
.dv-tag {position: absolute; left: 10px; top: 8px; z-index: 2; font: 600 10px/1 var(--mono); letter-spacing: .14em;
  text-transform: uppercase; color: #f0c372; text-shadow: 0 0 6px rgba(255,170,60,.4);}
.dv[data-state=listening] .dv-live, .dv[data-state=thinking] .dv-live {opacity: 1;}
.dv[data-state=listening] .dv-reel, .dv[data-state=thinking] .dv-reel {opacity: 0;}
.dv[data-state=waiting] .dv-live {opacity: 1; top: auto; height: 34%;
  background: linear-gradient(transparent, rgba(0,0,0,.82) 45%);}
.dv-empty {position: absolute; inset: 0; display: none; align-items: center; justify-content: center;
  font: 600 11px/1.4 var(--mono); letter-spacing: .18em; text-transform: uppercase; color: #6e5433;}
.dv-empty.on {display: flex;}
.dv[data-state=listening] .dv-empty, .dv[data-state=thinking] .dv-empty {display: none;}
.dv-say {margin: 0; min-height: 1.35em; font-size: clamp(15px, 1.35vw, 19px); line-height: 1.35; color: var(--cream);
  text-shadow: 0 0 12px rgba(255,225,180,.16);}
.dv-say.err {color: #ff9b86;}
.dv-facts {margin: 0; min-height: 1.4em; font: 500 11px/1.4 var(--mono); letter-spacing: .04em; color: #a8834a;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.dv[data-state=listening] .dv-facts, .dv[data-state=thinking] .dv-facts {visibility: hidden;}

/* the big button in its speaker grille */
.dv-voice {grid-area: voice; display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: clamp(12px, 2vh, 20px); min-height: 0;}
.dv-grille {--g: min(calc(var(--voice) - 24px), 54vh, 400px); position: relative; flex: none;
  width: var(--g); height: var(--g); border-radius: 50%;
  background: radial-gradient(circle, #090807 1.5px, transparent 1.95px) 0 0 / 8px 8px,
    radial-gradient(circle at 50% 30%, #2e2c29 0%, #1d1c1a 72%);
  box-shadow: inset 0 4px 10px rgba(0,0,0,.75), inset 0 -2px 3px rgba(255,255,255,.04),
    0 0 0 6px #2b2926, 0 0 0 7px rgba(0,0,0,.55), 0 1px 0 7px rgba(255,255,255,.06);}
.dv-grille::after {content: ""; position: absolute; inset: 0; border-radius: 50%; pointer-events: none; opacity: 0;
  background: radial-gradient(circle, rgba(255,196,110,.22), transparent 64%); transition: opacity .5s ease;}
.dv[data-state=playing] .dv-grille::after {opacity: 1; animation: dv-glow 1.8s ease-in-out infinite;}
@keyframes dv-glow {50% {opacity: .45;}}
.dv-ring {position: absolute; inset: 0; pointer-events: none;
  --r: calc(var(--g) * .355); --led: clamp(5px, calc(var(--g) * .02), 8px);}
.dv-ring::before {content: ""; position: absolute; left: 50%; top: 50%; border-radius: 50%;
  width: calc(var(--r) * 2 + var(--led) * 3.4); height: calc(var(--r) * 2 + var(--led) * 3.4);
  transform: translate(-50%, -50%); background: #151412;
  box-shadow: inset 0 1px 3px rgba(0,0,0,.85), 0 1px 0 rgba(255,255,255,.05);}
.dv-ring i {position: absolute; left: 50%; top: 50%; width: var(--led); height: var(--led); border-radius: 50%;
  margin: calc(var(--led) / -2) 0 0 calc(var(--led) / -2); background: #0f0e0c;
  box-shadow: inset 0 1px 1px rgba(0,0,0,.9), 0 1px 0 rgba(255,255,255,.06);
  transform: rotate(var(--a)) translateY(calc(var(--r) * -1)); transition: background .12s, box-shadow .12s;}
.dv-ring i[data-l="1"] {background: var(--lc); box-shadow: 0 0 5px var(--lc), 0 0 10px var(--lcg);}
.dv-ring i[data-l="2"] {background: #fffaf0; box-shadow: 0 0 6px var(--lc), 0 0 14px var(--lc);}
.dv .dv-orb {--b: calc(var(--g) * .56); position: absolute; left: 50%; top: 50%; z-index: 2;
  width: var(--b); height: var(--b); margin: calc(var(--b) / -2) 0 0 calc(var(--b) / -2);
  appearance: none; -webkit-appearance: none; border: 0; padding: 0; border-radius: 50%; cursor: pointer;
  background: conic-gradient(from 200deg, #8f897f, #4b4742, #a09a90, #46423d, #827c72, #4b4742, #8f897f);
  box-shadow: 0 12px 26px rgba(0,0,0,.65), 0 4px 8px rgba(0,0,0,.5), 0 0 0 1px rgba(0,0,0,.6);
  transition: box-shadow .12s ease;}
.dv[data-state=listening] .dv-orb {box-shadow: 0 12px 26px rgba(0,0,0,.65), 0 0 0 1px rgba(0,0,0,.6),
  0 0 calc(10px + var(--lvl, 0) * 46px) rgba(255,90,70, calc(.18 + var(--lvl, 0) * .5));}
.dv .dv-orb:focus-visible {outline: 2px solid var(--amber); outline-offset: 6px;}
.dv-cap {position: absolute; inset: 6%; border-radius: 50%; display: flex; align-items: center; justify-content: center;
  background: radial-gradient(circle at 50% 28%, #423e39 0%, #2b2926 55%, #1e1d1b 100%);
  box-shadow: inset 0 2px 2px rgba(255,255,255,.09), inset 0 -8px 18px rgba(0,0,0,.55), 0 0 0 1px rgba(0,0,0,.5);
  transition: transform .08s ease, box-shadow .08s ease;}
.dv .dv-orb:active .dv-cap {transform: scale(.97); box-shadow: inset 0 5px 14px rgba(0,0,0,.65), 0 0 0 1px rgba(0,0,0,.5);}
.dv-icon {width: 28%; height: 28%; display: flex; color: #d6cfc2; transition: color .2s, filter .2s;}
.dv-icon svg {width: 100%; height: 100%; fill: currentColor;}
.dv[data-state=idle] .dv-icon {animation: dv-breathe 3.2s ease-in-out infinite;}
.dv[data-state=waiting] .dv-icon {color: #8ff0b4; filter: drop-shadow(0 0 8px rgba(110,230,150,.7));}
.dv[data-state=listening] .dv-icon {color: #ff8b7a; filter: drop-shadow(0 0 8px rgba(255,100,80,.8));}
.dv[data-state=thinking] .dv-icon {color: #ffc76a; filter: drop-shadow(0 0 8px rgba(255,180,80,.7));}
.dv[data-state=playing] .dv-icon {color: #ffe7bd; filter: drop-shadow(0 0 8px rgba(255,220,160,.6));}
@keyframes dv-breathe {50% {color: #f3eadb; filter: drop-shadow(0 0 7px rgba(255,200,120,.5));}}
.dv-voice-label {display: flex; flex-direction: column; align-items: center; gap: 2px;}

/* the control deck */
.dv-deck {grid-area: deck; display: grid; grid-template-columns: minmax(0, 1fr) auto auto auto; align-items: center;
  gap: clamp(16px, 2vw, 34px);}
.dv-changebox {display: grid; grid-template-columns: minmax(0, 1fr); row-gap: 6px; align-items: center; min-width: 0;}
.dv-fader {--v: 50%; position: relative; height: 68px; min-width: 0;}
.dv-slot {position: absolute; left: 13px; right: 13px; top: 18px; height: 8px; border-radius: 4px; overflow: hidden;
  background: #0b0a09; box-shadow: inset 0 2px 3px rgba(0,0,0,.9), 0 1px 0 rgba(255,255,255,.07);}
.dv-slot-glow {position: absolute; left: 0; top: 2px; bottom: 2px; width: var(--v); border-radius: 3px;
  background: linear-gradient(90deg, rgba(255,170,60,.22), rgba(255,184,84,.8)); box-shadow: 0 0 8px rgba(255,170,60,.5);}
.dv-ticks {position: absolute; left: 13px; right: 13px; top: 47px; height: 9px;}
.dv-ticks i {position: absolute; top: 0; width: 1px; height: 5px; margin-left: -.5px; background: #6e685f;}
.dv-ticks i.big {height: 9px; background: #9a9387;}
.dv-ends {position: absolute; left: 0; right: 0; top: 57px; display: flex; justify-content: space-between;}
.dv .dv-range {position: absolute; left: 0; top: 0; z-index: 2; width: 100%; height: 44px; margin: 0; padding: 0;
  background: transparent; -webkit-appearance: none; appearance: none; cursor: grab; outline: none;}
.dv .dv-range:active {cursor: grabbing;}
.dv .dv-range::-webkit-slider-runnable-track {height: 44px; background: transparent; border: 0;}
.dv .dv-range::-moz-range-track {height: 44px; background: transparent; border: 0;}
.dv .dv-range::-moz-range-progress {background: transparent;}
.dv .dv-range::-webkit-slider-thumb {-webkit-appearance: none; appearance: none; width: 26px; height: 44px; border: 0;
  border-radius: 5px;
  background: linear-gradient(90deg, transparent 12px, #24211d 12px 14px, transparent 14px),
    repeating-linear-gradient(180deg, rgba(0,0,0,.12) 0 1px, rgba(255,255,255,.14) 1px 2px, transparent 2px 5px),
    linear-gradient(180deg, #f3eee6 0%, #d8d1c5 45%, #bdb5a8 55%, #ded8cd 100%);
  box-shadow: 0 7px 10px rgba(0,0,0,.6), 0 2px 3px rgba(0,0,0,.5), inset 0 1px 0 rgba(255,255,255,.85),
    inset 0 -2px 0 rgba(0,0,0,.2);}
.dv .dv-range::-moz-range-thumb {width: 26px; height: 44px; border: 0; border-radius: 5px;
  background: linear-gradient(90deg, transparent 12px, #24211d 12px 14px, transparent 14px),
    repeating-linear-gradient(180deg, rgba(0,0,0,.12) 0 1px, rgba(255,255,255,.14) 1px 2px, transparent 2px 5px),
    linear-gradient(180deg, #f3eee6 0%, #d8d1c5 45%, #bdb5a8 55%, #ded8cd 100%);
  box-shadow: 0 7px 10px rgba(0,0,0,.6), 0 2px 3px rgba(0,0,0,.5), inset 0 1px 0 rgba(255,255,255,.85),
    inset 0 -2px 0 rgba(0,0,0,.2);}
.dv .dv-range:focus-visible::-webkit-slider-thumb {outline: 2px solid var(--amber); outline-offset: 3px;}
.dv .dv-range:focus-visible::-moz-range-thumb {outline: 2px solid var(--amber); outline-offset: 3px;}
.dv-lcd {position: relative; align-self: stretch; display: flex; flex-direction: column; justify-content: center; gap: 3px;
  min-width: 0; margin: 0 5px 5px; padding: 7px 12px; border-radius: 8px; overflow: hidden;
  background: radial-gradient(ellipse at 50% 30%, #0e0f10, #060707);
  box-shadow: inset 0 0 0 1px #000, inset 0 2px 8px rgba(0,0,0,.9), 0 0 0 4px #171614, 0 0 0 5px rgba(0,0,0,.5),
    0 1px 0 5px rgba(255,255,255,.06);}
.dv-lcd::after {content: ""; position: absolute; inset: 0; pointer-events: none;
  background: linear-gradient(160deg, rgba(255,255,255,.07), transparent 40%),
    repeating-linear-gradient(0deg, rgba(255,255,255,.016) 0 1px, transparent 1px 3px);}
.dv-lcd-row {display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 0 10px;
  font-family: var(--mono);
  color: var(--amber); text-shadow: 0 0 8px rgba(255,170,60,.45);}
.dv-lcd-row b {font-size: 18px; font-weight: 600; letter-spacing: .04em;}
.dv-lcd-row span {font-size: 11px; letter-spacing: .04em; white-space: nowrap;}
.dv-words {min-height: 2.7em; font-size: 11px; line-height: 1.35; color: #c9a46a; text-shadow: 0 0 6px rgba(255,170,60,.2);}

/* the Recent dial */
.dv-knobwrap {display: flex; flex-direction: column; align-items: center; gap: 4px;}
.dv-dial {position: relative; width: 128px; height: 128px; touch-action: none;}
.dv-dots {position: absolute; inset: 0;}
.dv .dv-dot {position: absolute; left: 50%; top: 50%; width: 14px; height: 14px; margin: -7px 0 0 -7px; padding: 0;
  border: 0; background: none; cursor: pointer; transform: rotate(var(--a)) translateY(-58px);}
.dv .dv-dot::before {content: ""; position: absolute; left: 4px; top: 4px; width: 6px; height: 6px; border-radius: 50%;
  background: #15130f; box-shadow: inset 0 1px 1px rgba(0,0,0,.9), 0 1px 0 rgba(255,255,255,.05);
  transition: background .2s, box-shadow .2s;}
.dv .dv-dot.has::before {background: #6e4c1c; box-shadow: 0 0 3px rgba(255,170,60,.25);}
.dv .dv-dot.sel::before {background: #ffc25a; box-shadow: 0 0 6px #ffae33, 0 0 12px rgba(255,174,51,.5);}
.dv-knob {--rot: -135deg; position: absolute; left: 50%; top: 50%; width: 88px; height: 88px; margin: -44px 0 0 -44px;
  border-radius: 50%; cursor: grab; touch-action: none; outline: none; transform: rotate(var(--rot));
  transition: transform .4s cubic-bezier(.3,1.45,.5,1);
  background: repeating-conic-gradient(from 0deg, #5c5852 0deg 4deg, #2f2d2a 4deg 8deg);
  box-shadow: 0 9px 18px rgba(0,0,0,.6), 0 2px 4px rgba(0,0,0,.5), 0 0 0 1px rgba(0,0,0,.65);}
.dv-knob.turning {cursor: grabbing;}
.dv-knob:focus-visible {box-shadow: 0 9px 18px rgba(0,0,0,.6), 0 0 0 1px rgba(0,0,0,.65), 0 0 0 4px rgba(255,181,71,.55);}
.dv-knob-cap {position: absolute; inset: 7px; border-radius: 50%;
  background: radial-gradient(circle at 50% 50%, #c9a25c 0%, #b48d48 60%, #8d6c31 100%);
  box-shadow: inset 0 1px 1px rgba(255,240,200,.45), inset 0 -3px 6px rgba(0,0,0,.35), 0 0 0 1px rgba(0,0,0,.45);}
.dv-knob-cap::before {content: ""; position: absolute; inset: 16%; border-radius: 50%;
  background: radial-gradient(circle, #d9b874 0%, #bf9a52 100%);
  box-shadow: inset 0 1px 2px rgba(0,0,0,.3), 0 1px 0 rgba(255,240,200,.35);}
.dv-knob-mark {position: absolute; left: 50%; top: 9px; z-index: 1; width: 3px; height: 17px; margin-left: -1.5px;
  border-radius: 2px; background: #2a1f0e; box-shadow: 0 1px 0 rgba(255,240,200,.4);}
.dv-knob-shine {position: absolute; left: 50%; top: 50%; width: 74px; height: 74px; margin: -37px 0 0 -37px;
  border-radius: 50%; pointer-events: none;
  background: radial-gradient(circle at 34% 26%, rgba(255,255,255,.42), rgba(255,255,255,.08) 32%, transparent 56%),
    radial-gradient(circle at 70% 82%, rgba(0,0,0,.22), transparent 50%);}
.dv-dial.empty .dv-knob {cursor: default;}
.dv-dial-ends {display: flex; justify-content: space-between; width: 112px; margin-top: -18px;}

/* the Play / Pause dial: push to play or pause, turn to move through the piece */
.dv-arc {position: absolute; inset: 0; pointer-events: none;}
.dv-arc i {position: absolute; left: 50%; top: 50%; width: 5px; height: 5px; margin: -2.5px 0 0 -2.5px; border-radius: 50%;
  background: #15130f; box-shadow: inset 0 1px 1px rgba(0,0,0,.9), 0 1px 0 rgba(255,255,255,.05);
  transform: rotate(var(--a)) translateY(-58px); transition: background .15s, box-shadow .15s;}
.dv-arc i[data-l="1"] {background: #e09a3a; box-shadow: 0 0 4px rgba(255,170,60,.7);}
.dv-arc i[data-l="2"] {background: #fff1d2; box-shadow: 0 0 6px #ffae33, 0 0 12px rgba(255,174,51,.6);}
.dv-seek .dv-knob-cap {background: radial-gradient(circle at 50% 50%, #d9d6d0 0%, #a9a59d 62%, #7d7a73 100%);
  box-shadow: inset 0 1px 1px rgba(255,255,255,.55), inset 0 -3px 6px rgba(0,0,0,.35), 0 0 0 1px rgba(0,0,0,.45);}
.dv-seek .dv-knob-cap::before {background: radial-gradient(circle, #ebe9e4 0%, #c3bfb7 100%);
  box-shadow: inset 0 1px 2px rgba(0,0,0,.3), 0 1px 0 rgba(255,255,255,.45);}
.dv-seek .dv-knob-mark {background: #1d1c1a; box-shadow: 0 1px 0 rgba(255,255,255,.45);}

/* bottom strip */
.dv-bottom {grid-area: bottom; display: flex; align-items: flex-end; justify-content: space-between; gap: 18px;
  flex-wrap: wrap; padding-top: clamp(12px, 1.8vh, 18px); border-top: 1px solid rgba(0,0,0,.5);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.04);}
.dv-switches {display: flex; gap: clamp(22px, 3.2vw, 52px); flex-wrap: wrap; align-items: flex-end;}
.dv-sw {display: flex; flex-direction: column; gap: 7px; align-items: flex-start;}
.dv-sw-body {position: relative; display: flex; align-items: center; gap: 9px; cursor: pointer;}
.dv .dv-sw-body input {position: absolute; left: 0; top: 0; width: 1px; height: 1px; margin: 0; opacity: 0;
  pointer-events: none;}
.dv-sw-track {position: relative; flex: none; width: 46px; height: 20px; border-radius: 4px; background: #0d0c0b;
  box-shadow: inset 0 2px 3px rgba(0,0,0,.9), 0 1px 0 rgba(255,255,255,.07);}
.dv-sw-knob {position: absolute; top: 2px; left: 2px; width: 20px; height: 16px; border-radius: 3px;
  background: repeating-linear-gradient(90deg, rgba(0,0,0,.2) 0 1px, transparent 1px 3px),
    linear-gradient(180deg, #ebe5da, #b6aea0);
  box-shadow: 0 2px 3px rgba(0,0,0,.6), inset 0 1px 0 rgba(255,255,255,.75);
  transition: transform .16s cubic-bezier(.3,1.3,.5,1);}
.dv-sw-body input:checked + .dv-sw-track .dv-sw-knob {transform: translateX(22px);}
.dv-sw-body input:focus-visible + .dv-sw-track {outline: 2px solid var(--amber); outline-offset: 3px;}
.dv-sw-pos {font-size: 9px; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; color: #6c675f;
  transition: color .2s;}
.dv-sw-body:has(input:not(:checked)) .dv-sw-pos:first-child,
.dv-sw-body:has(input:checked) .dv-sw-pos:last-child {color: #ece5d7;}
.dv-sampkeys {display: flex; gap: 8px;}

/* narrower windows: the voice column and the gaps give a little room to the fader */
@media (max-width: 1400px) {
  .dv-panel {--voice: clamp(290px, 26vw, 440px);}
  .dv-deck {gap: clamp(12px, 1.4vw, 34px);}
}
/* narrower still: the fader and its display get a row of their own above the keys and the dials */
@media (max-width: 1240px) {
  .dv-deck {grid-template-columns: auto auto auto; grid-template-areas: "change change change" "keys recent seek";
    justify-content: space-between; row-gap: 12px;}
  .dv-changebox {grid-area: change; grid-template-columns: minmax(0, 1fr) minmax(190px, 250px); column-gap: 20px;}
  .dv-changebox > .dv-silk {grid-column: 1 / -1;}
  .dv-keys {grid-area: keys;}
  .dv-recentwrap {grid-area: recent;}
  .dv-seekwrap {grid-area: seek;}
}
/* phones and tall windows: one column */
@media (max-width: 820px) {
  .dv-panel {grid-template-columns: minmax(0, 1fr); grid-template-rows: auto auto auto auto auto;
    grid-template-areas: "top" "display" "voice" "deck" "bottom"; gap: 20px; padding: 36px 22px 30px;}
  .dv-display {height: clamp(220px, 34vh, 320px);}
  .dv-grille {--g: min(68vw, 260px);}
  .dv-deck {grid-template-columns: auto auto; grid-template-areas: "change change" "keys keys" "recent seek";
    justify-content: space-around; row-gap: 22px;}
  .dv-changebox {grid-area: change; grid-template-columns: minmax(0, 1fr);}
  .dv-keys {grid-area: keys; justify-self: center;}
  .dv-recentwrap {grid-area: recent;}
  .dv-seekwrap {grid-area: seek;}
  .dv-mic {display: none;}
  .dv-top {grid-template-columns: minmax(0, 1fr) auto;}
  .dv-mark {font-size: 19px;}
  .dv-screw.tl, .dv-screw.tr {top: 14px;}
  .dv-screw.bl, .dv-screw.br {bottom: 14px;}
  .dv-screw.tl, .dv-screw.bl {left: 14px;}
  .dv-screw.tr, .dv-screw.br {right: 14px;}
  .dv-bottom {flex-direction: column; align-items: stretch;}
  .dv-switches {justify-content: space-between; gap: 16px;}
}
"""
