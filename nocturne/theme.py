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


FORCE_DARK_JS = "() => { document.body.classList.add('dark'); }"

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
#nn-device-view {padding: 0 !important; gap: 0 !important;}
.dv {position: fixed; inset: 0; z-index: 40; display: grid; grid-template-rows: auto 1fr auto;
  color: #ece8e1; user-select: none; -webkit-user-select: none; overflow: hidden;
  background: radial-gradient(ellipse 80% 70% at 50% 38%, #1c1a18 0%, #0f0e0d 55%, #080807 100%);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif;}
.dv-top, .dv-bottom {display: flex; align-items: center; justify-content: space-between; gap: 16px;
  padding: 18px 26px;}
.dv-mark {font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif; font-size: 19px;
  letter-spacing: .01em;}
.dv-model {font-size: 12px; color: #6d6963; margin-left: 12px;}
.dv-model.demo {color: #e9bf63;}

.dv-stage {display: flex; flex-direction: column; align-items: center; justify-content: safe center;
  gap: clamp(10px, 1.9vh, 22px); padding: 4px 24px; min-height: 0; overflow-y: auto;}
.dv-orb {--size: clamp(160px, 30vmin, 330px); --lvl: 0; position: relative; width: var(--size);
  height: var(--size); border-radius: 50%; border: 0; padding: 0; background: none; cursor: pointer;
  color: inherit; outline: none; -webkit-tap-highlight-color: transparent; flex: none;}
.dv-halo {position: absolute; inset: 9%; border-radius: 50%; pointer-events: none; opacity: .0;
  background: radial-gradient(circle, rgba(236,232,225,.16) 0%, rgba(236,232,225,0) 70%);
  transform: scale(calc(1 + var(--lvl) * .32)); transition: transform .08s linear, opacity .4s;}
.dv[data-state=idle] .dv-halo {opacity: 1; animation: dv-breathe 4.5s ease-in-out infinite;}
.dv[data-state=waiting] .dv-halo, .dv[data-state=listening] .dv-halo {opacity: 1;
  background: radial-gradient(circle, rgba(255,91,74,.30) 0%, rgba(255,91,74,0) 70%);}
.dv[data-state=waiting] .dv-halo {background: radial-gradient(circle, rgba(95,211,141,.18) 0%, rgba(95,211,141,0) 70%);}
.dv[data-state=thinking] .dv-halo {opacity: 1; animation: dv-breathe 2.2s ease-in-out infinite;
  background: radial-gradient(circle, rgba(224,169,64,.22) 0%, rgba(224,169,64,0) 70%);}
.dv[data-state=playing] .dv-halo {opacity: 1;
  background: radial-gradient(circle, rgba(236,232,225,.22) 0%, rgba(236,232,225,0) 70%);}
.dv-ring {position: absolute; inset: 0; width: 100%; height: 100%; transform: rotate(-90deg);}
.dv-ring circle {fill: none;}
.dv-track {stroke: #2a2826; stroke-width: 1.5;}
.dv-arc {stroke: #e0a940; stroke-width: 2.5; stroke-linecap: round; stroke-dasharray: 578;
  stroke-dashoffset: 578; transition: stroke-dashoffset .3s ease, opacity .3s; opacity: 0;}
.dv[data-state=thinking] .dv-arc {opacity: 1;}
.dv-disc {position: absolute; inset: 11%; border-radius: 50%; display: flex; flex-direction: column;
  align-items: center; justify-content: center; gap: 6px; transition: transform .15s, background .3s;
  background: radial-gradient(circle at 50% 30%, #2a2826 0%, #1a1918 58%, #141312 100%);
  border: 1px solid #34312d;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.06), inset 0 -18px 40px rgba(0,0,0,.35), 0 28px 60px rgba(0,0,0,.55);}
.dv-orb:hover .dv-disc {background: radial-gradient(circle at 50% 30%, #302d2a 0%, #1d1c1a 58%, #161514 100%);}
.dv-orb:active .dv-disc {transform: scale(.985);}
.dv-orb:focus-visible .dv-disc {border-color: #e0a940;}
.dv[data-state=listening] .dv-disc {border-color: #5c2a24;}
.dv-big {font-size: clamp(26px, 4.6vmin, 46px); font-weight: 500; letter-spacing: .01em;
  font-variant-numeric: tabular-nums;}
.dv-small {font-size: 11px; letter-spacing: .16em; text-transform: uppercase; color: #8d887f;}
.dv-say {margin: 0; max-width: 34em; text-align: center; font-size: clamp(15px, 2.1vmin, 19px);
  line-height: 1.5; color: #d2cec6; min-height: 1.5em;}
.dv-say.err {color: #ff9a8c;}

.dv-screen {position: relative; width: min(880px, 88vw); height: clamp(70px, 11.5vh, 140px); flex: none;
  border-radius: 14px; overflow: hidden; background: #0b0b0a; border: 1px solid #23211f;
  box-shadow: inset 0 2px 12px rgba(0,0,0,.6);}
.dv-screen canvas, .dv-screen img {position: absolute; inset: 0; width: 100%; height: 100%; display: block;}
.dv-screen img {object-fit: fill; opacity: 0; transition: opacity .35s;}
.dv-screen img.on {opacity: 1;}
.dv-empty {position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  font-size: 12.5px; color: #4f4c48; letter-spacing: .02em;}
.dv-screen.has .dv-empty {display: none;}
.dv-tag {position: absolute; left: 10px; top: 8px; font-size: 10px; letter-spacing: .16em;
  text-transform: uppercase; color: #b0aba2; background: rgba(0,0,0,.55); padding: 3px 7px; border-radius: 6px;}
.dv-tag:empty {display: none;}
.dv-head {position: absolute; top: 0; bottom: 0; left: 0; width: 2px; background: #ece8e1;
  box-shadow: 0 0 10px rgba(236,232,225,.8); opacity: 0;}
.dv-head.on {opacity: .9;}
.dv-play {display: flex; align-items: center; justify-content: center; gap: 16px; flex-wrap: wrap;
  min-height: 40px; visibility: hidden; flex: none;}
.dv-play.on {visibility: visible;}
.dv-playbtn {display: inline-flex; align-items: center; gap: 9px; font: inherit; font-size: 14.5px; font-weight: 600;
  color: #141312; background: #ece8e1; border: 0; border-radius: 999px; padding: 10px 22px 10px 17px;
  cursor: pointer; box-shadow: 0 8px 24px rgba(0,0,0,.45); transition: background .15s, transform .1s;}
.dv-playbtn:hover {background: #ffffff;}
.dv-playbtn:active {transform: scale(.97);}
.dv-playbtn:focus-visible {outline: 2px solid #e0a940; outline-offset: 3px;}
.dv-playbtn svg {width: 14px; height: 14px; fill: currentColor;}
.dv-playbtn.playing {background: #e9bf63;}
.dv[data-state=listening] .dv-play, .dv[data-state=thinking] .dv-play {visibility: hidden;}
.dv-facts {font-size: 12.5px; color: #8d887f; font-variant-numeric: tabular-nums;}

.dv-controls {display: flex; align-items: center; gap: 12px; flex-wrap: wrap; justify-content: center;}
.dv-seg {display: inline-flex; padding: 3px; border-radius: 999px; background: #151413;
  border: 1px solid #2c2a27;}
.dv-seg button, .dv-new, .dv-link {font: inherit; font-size: 13px; color: #b0aba2; background: none;
  border: 0; cursor: pointer; border-radius: 999px; padding: 8px 15px; transition: background .15s, color .15s;}
.dv-seg button:hover {color: #ece8e1;}
.dv-seg button.on {background: #ece8e1; color: #141312; font-weight: 600;}
.dv-seg-label {font-size: 12px; color: #6d6963; margin-right: 2px;}
.dv-fader {display: flex; flex-direction: column; gap: 3px; width: clamp(190px, 26vw, 320px); padding-top: 15px;}
.dv .dv-range {-webkit-appearance: none; appearance: none; width: 100%; height: 18px; margin: 0; padding: 0;
  background: transparent; cursor: pointer; border: 0 !important; box-shadow: none !important; outline: none;}
.dv .dv-range::-webkit-slider-runnable-track {height: 4px; border-radius: 2px;
  background: linear-gradient(90deg, #e0a940 var(--v, 50%), #2c2a27 var(--v, 50%));}
.dv .dv-range::-moz-range-track {height: 4px; border-radius: 2px; background: #2c2a27;}
.dv .dv-range::-moz-range-progress {height: 4px; border-radius: 2px; background: #e0a940;}
.dv .dv-range::-webkit-slider-thumb {-webkit-appearance: none; width: 18px; height: 18px; margin-top: -7px;
  border-radius: 50%; border: 0; background: #ece8e1; box-shadow: 0 2px 8px rgba(0,0,0,.6);}
.dv .dv-range::-moz-range-thumb {width: 18px; height: 18px; border-radius: 50%; border: 0; background: #ece8e1;
  box-shadow: 0 2px 8px rgba(0,0,0,.6);}
.dv .dv-range:focus-visible::-webkit-slider-thumb {box-shadow: 0 0 0 3px rgba(224,169,64,.55);}
.dv .dv-range:focus-visible::-moz-range-thumb {box-shadow: 0 0 0 3px rgba(224,169,64,.55);}
.dv-ends {display: flex; justify-content: space-between; font-size: 11px; color: #6d6963;}
.dv-readout {display: flex; flex-direction: column; line-height: 1.3; min-width: 8.2em;}
.dv-readout b {font-size: 14.5px; font-weight: 600; color: #ece8e1; font-variant-numeric: tabular-nums;}
.dv-readout small {font-size: 11.5px; color: #8d887f; font-variant-numeric: tabular-nums; white-space: nowrap;}
.dv-words {font-size: 12.5px; color: #8d887f; min-height: 18px; text-align: center; margin-top: -6px;}
.dv-shelf {width: min(880px, 88vw); display: flex; align-items: center; gap: 14px; flex: none;
  border-top: 1px solid #1f1d1b; padding-top: clamp(8px, 1.4vh, 14px);}
.dv-shelf-label {font-size: 10.5px; letter-spacing: .16em; text-transform: uppercase; color: #6d6963; flex: none;}
.dv-shelf-list {display: flex; gap: 8px; overflow-x: auto; flex: 1; padding: 2px; scrollbar-width: thin;
  scrollbar-color: #2c2a27 transparent;}
.dv-shelf-empty {font-size: 12px; color: #4f4c48; padding: 10px 0;}
.dv-card {flex: none; display: flex; align-items: center; gap: 9px; padding: 5px 12px 5px 5px; border-radius: 12px;
  background: #141312; border: 1px solid #262422; color: #b0aba2; font: inherit; cursor: pointer; text-align: left;
  transition: border-color .15s, background .15s, color .15s;}
.dv-card:hover {border-color: #3d3a36; color: #ece8e1;}
.dv-card.cur {border-color: #6b5222; background: #1b1813; color: #ece8e1;}
.dv-card.playing {border-color: #e0a940;}
.dv-card:focus-visible {outline: 2px solid #e0a940; outline-offset: 2px;}
.dv-thumb {position: relative; width: 56px; height: 34px; border-radius: 8px; overflow: hidden; background: #0b0b0a; flex: none;}
.dv-thumb img {width: 100%; height: 100%; object-fit: fill; display: block; opacity: .8;}
.dv-thumb i {position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  background: rgba(0,0,0,.32); color: #ece8e1;}
.dv-thumb svg {width: 13px; height: 13px; fill: currentColor; filter: drop-shadow(0 1px 2px rgba(0,0,0,.8));}
.dv-card.playing .dv-thumb i {background: rgba(224,169,64,.4);}
.dv-card-text {display: flex; flex-direction: column; line-height: 1.3;}
.dv-card-text b {font-size: 12px; font-weight: 600; color: inherit; white-space: nowrap; font-variant-numeric: tabular-nums;}
.dv-card-text small {font-size: 11px; color: #6d6963; white-space: nowrap;}
.dv-samp {display: inline-flex; align-items: center; gap: 8px;}
.dv-seg-small {padding: 2px;}
.dv-seg-small button {font-size: 12px; padding: 5px 11px;}
.dv-new {border: 1px solid #3a3835; color: #ece8e1; padding: 8px 17px;}
.dv-new:hover {border-color: #e0a940; color: #f1d597;}
.dv-controls button:disabled {opacity: .35; cursor: default;}
.dv-link {padding: 6px 4px; color: #8d887f;}
.dv-link:hover {color: #ece8e1;}
.dv-switches {display: flex; gap: 18px; align-items: center;}
.dv-switch {display: inline-flex; align-items: center; gap: 8px; font-size: 12.5px; color: #8d887f; cursor: pointer;}
.dv .dv-switch input {appearance: none; -webkit-appearance: none; width: 28px; height: 16px; border-radius: 999px;
  background: #2a2826; position: relative; cursor: pointer; transition: background .2s; margin: 0;
  border: 0 !important; box-shadow: none !important; outline: none;}
.dv .dv-switch input:focus-visible {outline: 2px solid #e0a940; outline-offset: 2px;}
.dv-switch input::after {content: ""; position: absolute; top: 2px; left: 2px; width: 12px; height: 12px;
  border-radius: 50%; background: #8d887f; transition: transform .2s, background .2s;}
.dv .dv-switch input:checked {background: #6b5222;}
.dv-switch input:checked::after {transform: translateX(12px); background: #f1d597;}
.dv-switch:hover {color: #ece8e1;}
.dv-left, .dv-right {display: flex; align-items: center; gap: 18px;}
.dv-right {justify-content: flex-end;}

@keyframes dv-breathe {0%, 100% {opacity: .55;} 50% {opacity: 1;}}
@media (max-width: 640px) {
  .dv-top, .dv-bottom {padding: 14px 16px;}
  .dv-model {display: none;}
  .dv-bottom {flex-direction: column-reverse; gap: 10px;}
  .dv-switches {gap: 12px;}
  .dv-right {flex-wrap: wrap; justify-content: center; gap: 10px 16px;}
  .dv-stage {gap: 8px;}
  .dv-orb {--size: 140px;}
  .dv-shelf-label {display: none;}
  .dv-facts {font-size: 11.5px; text-align: center;}
}
"""
