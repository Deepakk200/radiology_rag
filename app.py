"""
app.py — Flask backend for RadiologyAI web interface (Enhanced v2).
Place this at the project root: C:/Users/nagir/Desktop/radiology_rag/app.py

Run with:
    python app.py

Then open: http://localhost:5000
"""

import os
import sys
import tempfile
import threading
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string, Response

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

_pipeline = None
_pipeline_lock = threading.Lock()

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                from orchestrator.pipeline import Pipeline
                _pipeline = Pipeline()
    return _pipeline



HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Chest X-Ray Intelligence</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,300;0,9..144,500;0,9..144,700;1,9..144,400&family=Plus+Jakarta+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&family=Fira+Code:wght@400;500&display=swap" rel="stylesheet" media="print" onload="this.media='all'">
<noscript><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,300;0,9..144,500;0,9..144,700;1,9..144,400&family=Plus+Jakarta+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&family=Fira+Code:wght@400;500&display=swap"></noscript>
<style>
/* ── Reset ── */
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}

/* ── Design tokens ── */
:root{
  /* Surfaces */
  --s0:#ffffff;
  --s1:#f8f7f4;
  --s2:#f1efe9;
  --s3:#e9e5db;
  --s4:#ddd9cd;
  /* Ink */
  --ink:#18140e;
  --ink2:#4a4236;
  --ink3:#8c8075;
  --ink4:#b8b0a4;
  /* Amber / brand */
  --a:  #d4620a;
  --a2: #f07820;
  --a3: #fdecd8;
  --a4: rgba(212,98,10,0.10);
  --a5: rgba(212,98,10,0.06);
  /* Teal / chat */
  --t:  #0a7a6c;
  --t2: #ddf2ee;
  --t3: rgba(10,122,108,0.09);
  /* Blue / entity */
  --b:  #1a50a0;
  --b2: #e4ecf9;
  /* Status */
  --g:  #166534; --g2:#dcfce7;
  --r:  #b91c1c; --r2:#fee2e2;
  /* Borders */
  --br: rgba(24,20,14,0.09);
  --br2:rgba(24,20,14,0.16);
  --br3:rgba(24,20,14,0.28);
  /* Radii */
  --rr: 10px; --rr2:16px; --rr3:22px;
  /* Shadow */
  --sh:  0 1px 3px rgba(24,20,14,0.07),0 4px 14px rgba(24,20,14,0.05);
  --sh2: 0 2px 8px rgba(24,20,14,0.09),0 8px 28px rgba(24,20,14,0.07);
  --sh3: 0 4px 20px rgba(24,20,14,0.12),0 16px 48px rgba(24,20,14,0.08);
  /* Fonts */
  --fd:'Fraunces','Georgia',serif;
  --fb:'Plus Jakarta Sans','Segoe UI',system-ui,sans-serif;
  --fm:'Fira Code','Consolas','Courier New',monospace;
  /* Transitions */
  --tr:0.20s ease;
  /* Sidebar */
  --sw:340px;
}

html{scroll-behavior:smooth}
body{
  font-family:var(--fb);background:var(--s1);color:var(--ink);
  min-height:100vh;overflow:hidden;
  -webkit-font-smoothing:antialiased;
}

/* ── Paper grain ── */
body::before{
  content:'';position:fixed;inset:0;z-index:0;pointer-events:none;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='300'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.68' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='300' height='300' filter='url(%23n)' opacity='0.032'/%3E%3C/svg%3E");
  opacity:0.55;
}

/* ── Root layout ── */
.shell{position:relative;z-index:1;display:flex;height:100vh;overflow:hidden}

/* ════════════════════════════════════════════════
   SIDEBAR
════════════════════════════════════════════════ */
.sidebar{
  width:var(--sw);flex-shrink:0;
  background:var(--s0);border-right:1px solid var(--br);
  display:flex;flex-direction:column;overflow:hidden;
  transition:width var(--tr),opacity var(--tr);
}
.sidebar.closed{width:0;opacity:0;pointer-events:none}

/* ─ Logo strip ─ */
.logo-strip{
  padding:16px 18px 13px;border-bottom:1px solid var(--br);
  display:flex;align-items:center;gap:10px;flex-shrink:0;
}
.logo-gem{
  width:34px;height:34px;border-radius:9px;flex-shrink:0;
  background:linear-gradient(135deg,var(--a),var(--a2));
  display:flex;align-items:center;justify-content:center;
  font-size:1.1rem;box-shadow:0 3px 10px rgba(212,98,10,0.28);
}
.logo-text{line-height:1.2}
.logo-text .app-name{
  font-family:var(--fd);font-size:0.96rem;font-weight:500;
  color:var(--ink);letter-spacing:-0.01em;
}
.logo-text .app-name em{color:var(--a);font-style:italic}
.logo-text .app-sub{font-size:0.6rem;color:var(--ink3);font-family:var(--fm);letter-spacing:0.06em;text-transform:uppercase}
.logo-pill{
  margin-left:auto;font-family:var(--fm);font-size:0.48rem;
  letter-spacing:0.1em;text-transform:uppercase;
  padding:2px 7px;border-radius:20px;
  background:var(--a3);border:1px solid rgba(212,98,10,0.18);color:var(--a);
  flex-shrink:0;
}

/* ─ Input section ─ */
.input-wrap{
  padding:14px 16px;border-bottom:1px solid var(--br);
  display:flex;flex-direction:column;gap:10px;flex-shrink:0;
}
.field-lbl{
  font-family:var(--fm);font-size:0.53rem;letter-spacing:0.14em;
  text-transform:uppercase;color:var(--ink3);
  display:flex;align-items:center;gap:6px;margin-bottom:5px;
}
.field-lbl::after{content:'';flex:1;height:1px;background:var(--br)}

/* Upload */
.drop-zone{
  border:1.5px dashed var(--br2);border-radius:var(--rr);
  padding:16px 10px;text-align:center;cursor:pointer;
  background:var(--s1);transition:all var(--tr);position:relative;overflow:hidden;
}
.drop-zone:hover,.drop-zone.on{border-color:var(--a);background:var(--a3)}
.drop-zone input{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.dz-icon{font-size:1.5rem;margin-bottom:5px}
/* CHANGED: 0.73rem → 0.88rem */
.dz-title{font-size:0.88rem;font-weight:600;color:var(--ink2);margin-bottom:2px}
/* CHANGED: 0.59rem → 0.72rem */
.dz-sub{font-size:0.72rem;color:var(--ink3);font-family:var(--fm)}

/* Preview */
.img-preview{
  display:none;border-radius:var(--rr);overflow:hidden;
  border:1px solid var(--br2);position:relative;background:#000;
}
.img-preview img{width:100%;display:block;max-height:140px;object-fit:contain;opacity:0.9}
.img-preview-bar{
  position:absolute;bottom:0;left:0;right:0;
  background:linear-gradient(transparent,rgba(0,0,0,0.62));
  padding:5px 8px;
}
.img-preview-name{font-family:var(--fm);font-size:0.52rem;color:rgba(255,255,255,0.78);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.img-btns{display:flex;gap:5px;margin-top:5px}
.btn-img{
  flex:1;padding:5px 6px;background:var(--s2);border:1px solid var(--br);
  border-radius:7px;color:var(--ink2);font-family:var(--fb);font-size:0.6rem;
  font-weight:500;cursor:pointer;transition:all var(--tr);
  display:flex;align-items:center;justify-content:center;gap:3px;
}
.btn-img:hover{background:var(--s3);border-color:var(--br2)}
.btn-img.rm:hover{background:var(--r2);border-color:rgba(185,28,28,0.25);color:var(--r)}

/* Textarea */
.findings-ta{
  width:100%;background:var(--s1);border:1px solid var(--br);
  border-radius:var(--rr);color:var(--ink);font-family:var(--fb);
  /* CHANGED: 0.77rem → 0.92rem */
  font-size:0.92rem;line-height:1.65;padding:9px 11px;
  resize:none;height:78px;outline:none;transition:all var(--tr);
}
.findings-ta::placeholder{color:var(--ink4)}
.findings-ta:focus{border-color:var(--a);background:var(--s0);box-shadow:0 0 0 3px var(--a4)}

/* CTA buttons */
.cta-row{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:2px}
.btn-analyze{
  padding:10px 8px;background:linear-gradient(135deg,var(--a),var(--a2));
  border:none;border-radius:var(--rr);color:#fff;
  font-family:var(--fb);
  /* CHANGED: 0.76rem → 0.88rem */
  font-size:0.88rem;font-weight:700;
  cursor:pointer;transition:all var(--tr);
  display:flex;align-items:center;justify-content:center;gap:6px;
  letter-spacing:0.01em;box-shadow:0 3px 10px rgba(212,98,10,0.22);
}
.btn-analyze:hover{transform:translateY(-1px);box-shadow:0 5px 16px rgba(212,98,10,0.32)}
.btn-analyze:disabled{opacity:0.4;cursor:not-allowed;transform:none;box-shadow:none}
.btn-new-res{
  padding:10px 8px;background:var(--s2);border:1px solid var(--br2);
  border-radius:var(--rr);color:var(--ink2);font-family:var(--fb);
  /* CHANGED: 0.76rem → 0.88rem */
  font-size:0.88rem;font-weight:500;cursor:pointer;transition:all var(--tr);
  display:flex;align-items:center;justify-content:center;gap:6px;
}
.btn-new-res:hover{background:var(--s3);color:var(--ink)}
.btn-new-res:disabled{opacity:0.35;cursor:not-allowed}

/* Progress */
.prog{height:2px;background:var(--br);border-radius:2px;overflow:hidden;margin-top:3px;display:none}
.prog-fill{height:100%;background:linear-gradient(90deg,var(--a),var(--a2));border-radius:2px;animation:prog 1.8s ease-in-out infinite;width:0}
@keyframes prog{0%{width:0;margin-left:0}50%{width:62%;margin-left:0}100%{width:0;margin-left:100%}}

/* ─ Session list ─ */
.sess-hdr{
  padding:11px 16px 7px;display:flex;align-items:center;justify-content:space-between;flex-shrink:0;
}
.btn-clr-all{
  font-family:var(--fm);font-size:0.52rem;text-transform:uppercase;
  letter-spacing:0.06em;background:none;border:none;color:var(--ink3);cursor:pointer;transition:color var(--tr);
}
.btn-clr-all:hover{color:var(--r)}
.sess-scroll{flex:1;overflow-y:auto;padding:0 9px 10px;display:flex;flex-direction:column;gap:4px}
.sess-scroll::-webkit-scrollbar{width:3px}
.sess-scroll::-webkit-scrollbar-thumb{background:var(--br2);border-radius:3px}
.sess-empty{
  font-size:0.67rem;color:var(--ink3);text-align:center;
  padding:22px 10px;font-family:var(--fm);line-height:2;
}
.sess-card{
  padding:8px 9px;border-radius:var(--rr);border:1px solid var(--br);
  background:var(--s1);cursor:pointer;transition:all var(--tr);position:relative;
}
.sess-card:hover{border-color:var(--br2);background:var(--s2)}
.sess-card.active{border-color:var(--a);background:var(--a3)}
.sess-row1{display:flex;align-items:center;gap:5px}
/* CHANGED: 0.57rem → 0.70rem */
.sess-name{
  font-family:var(--fm);font-size:0.70rem;color:var(--a);
  letter-spacing:0.03em;flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.sess-actions{display:flex;gap:2px;opacity:0;transition:opacity var(--tr)}
.sess-card:hover .sess-actions{opacity:1}
.sess-btn{
  width:19px;height:19px;background:none;border:none;cursor:pointer;
  color:var(--ink3);border-radius:4px;display:flex;align-items:center;justify-content:center;
  font-size:9px;transition:all var(--tr);
}
.sess-btn:hover{background:var(--s3);color:var(--ink)}
.sess-btn.del:hover{background:var(--r2);color:var(--r)}
/* CHANGED: 0.64rem → 0.76rem */
.sess-snip{font-size:0.76rem;color:var(--ink3);margin-top:2px;line-height:1.4;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
/* CHANGED: 0.52rem → 0.65rem */
.sess-ts{font-family:var(--fm);font-size:0.65rem;color:var(--ink4);margin-top:1px}

/* ════════════════════════════════════════════════
   MAIN AREA
════════════════════════════════════════════════ */
.main{flex:1;display:flex;flex-direction:column;overflow:hidden;background:var(--s1)}

/* ─ Top bar ─ */
.topbar{
  height:50px;display:flex;align-items:center;gap:10px;padding:0 22px;
  background:rgba(248,247,244,0.94);border-bottom:1px solid var(--br);
  backdrop-filter:blur(14px);flex-shrink:0;position:relative;z-index:10;
}
.tb-toggle{
  width:30px;height:30px;background:none;border:1px solid var(--br);
  border-radius:8px;cursor:pointer;display:flex;flex-direction:column;
  align-items:center;justify-content:center;gap:3.5px;transition:all var(--tr);
}
.tb-toggle:hover{background:var(--s2);border-color:var(--br2)}
.tb-toggle span{display:block;width:12px;height:1.5px;background:var(--ink2);border-radius:1px}
.tb-headline{
  font-family:var(--fd);font-size:1.05rem;font-weight:500;
  color:var(--ink);letter-spacing:-0.01em;
}
.tb-headline em{color:var(--a);font-style:italic}
.tb-right{margin-left:auto;display:flex;align-items:center;gap:8px}
.btn-chat-toggle{
  display:flex;align-items:center;gap:7px;padding:6px 14px;
  background:var(--t);border:none;border-radius:8px;
  color:#fff;font-family:var(--fb);font-size:0.7rem;font-weight:600;
  cursor:pointer;letter-spacing:0.02em;transition:all var(--tr);
  box-shadow:0 2px 8px rgba(10,122,108,0.22);
}
.btn-chat-toggle:hover{transform:translateY(-1px);box-shadow:0 4px 14px rgba(10,122,108,0.30)}
.btn-chat-toggle.close-mode{background:var(--s3);color:var(--ink2);box-shadow:none;border:1px solid var(--br2)}
.btn-chat-toggle.close-mode:hover{background:var(--s4);color:var(--ink)}
.online-chip{
  display:flex;align-items:center;gap:5px;padding:4px 10px;
  background:var(--g2);border:1px solid rgba(22,101,52,0.18);border-radius:20px;
}
.online-dot{width:5px;height:5px;border-radius:50%;background:var(--g);animation:pulse-g 2s ease-in-out infinite}
@keyframes pulse-g{0%,100%{opacity:1}50%{opacity:0.45}}
.online-lbl{font-family:var(--fm);font-size:0.56rem;color:var(--g);letter-spacing:0.06em}

/* ─ Content row ─ */
.content-row{flex:1;display:flex;overflow:hidden}

/* ─ Analysis pane ─ */
.analysis-pane{
  flex:1;overflow-y:auto;padding:30px 36px;
  display:flex;flex-direction:column;
}
.analysis-pane::-webkit-scrollbar{width:4px}
.analysis-pane::-webkit-scrollbar-thumb{background:var(--br2);border-radius:4px}

/* Welcome */
.welcome-view{
  flex:1;display:flex;flex-direction:column;align-items:center;
  justify-content:center;text-align:center;padding:30px 20px;
}
@keyframes fade-in{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:translateY(0)}}
.welcome-badge{
  display:inline-flex;align-items:center;gap:7px;
  padding:5px 14px;border-radius:20px;
  background:var(--a3);border:1px solid rgba(212,98,10,0.18);
  font-family:var(--fm);font-size:0.58rem;color:var(--a);
  letter-spacing:0.08em;text-transform:uppercase;margin-bottom:22px;
}
.welcome-blob{
  width:86px;height:86px;margin:0 auto 24px;
  background:radial-gradient(circle at 38% 38%,var(--a3),var(--s2));
  border:1.5px solid rgba(212,98,10,0.16);
  border-radius:50%;display:flex;align-items:center;justify-content:center;
  font-size:2.3rem;box-shadow:0 8px 28px rgba(212,98,10,0.10);
  animation:bob 4s ease-in-out infinite;
}
@keyframes bob{0%,100%{transform:translateY(0) scale(1)}50%{transform:translateY(-7px) scale(1.02)}}
.welcome-h1{
  font-family:var(--fd);font-size:2.4rem;font-weight:700;
  color:var(--ink);letter-spacing:-0.03em;line-height:1.1;margin-bottom:11px;
}
.welcome-h1 em{color:var(--a);font-style:italic}
.welcome-p{
  color:var(--ink2);font-size:0.78rem;line-height:1.8;
  max-width:400px;margin:0 auto 28px;
}

/* About card */
.about-card{
  background:var(--s0);border:1px solid var(--br);border-radius:var(--rr2);
  width:100%;max-width:520px;margin:0 auto 24px;
  box-shadow:var(--sh);overflow:hidden;
}
.about-head{
  display:flex;align-items:center;justify-content:space-between;
  padding:13px 18px;cursor:pointer;user-select:none;
  background:linear-gradient(to right,var(--a3),var(--s0));
  border-bottom:1px solid var(--br);transition:background var(--tr);
}
.about-head:hover{background:linear-gradient(to right,rgba(253,236,216,0.8),var(--s0))}
.about-head-l{display:flex;align-items:center;gap:8px}
.about-head-icon{font-size:0.85rem}
.about-head-title{font-family:var(--fb);font-size:0.8rem;font-weight:600;color:var(--ink)}
.about-chevron{
  width:18px;height:18px;color:var(--ink3);transition:transform var(--tr);
  display:flex;align-items:center;justify-content:center;font-size:10px;
}
.about-chevron.up{transform:rotate(180deg)}
/* CHANGED: 0.79rem → 0.80rem (reduced back from 0.92rem) */
.about-body{
  padding:14px 18px;font-size:0.80rem;color:var(--ink2);line-height:1.78;
  border-bottom:1px solid var(--br);
}
.stack-row{display:flex;flex-wrap:wrap;gap:5px;margin-top:10px}
.stack-chip{
  font-family:var(--fm);font-size:0.56rem;padding:2px 8px;border-radius:20px;
  background:var(--s2);border:1px solid var(--br);color:var(--ink2);
}

/* Cap cards */
.cap-row{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;max-width:520px;width:100%}
.cap{
  background:var(--s0);border:1px solid var(--br);border-radius:var(--rr);
  padding:14px 12px;transition:all var(--tr);box-shadow:var(--sh);text-align:left;
}
.cap:hover{border-color:var(--br2);transform:translateY(-2px);box-shadow:var(--sh2)}
.cap-ic{font-size:1.1rem;margin-bottom:7px}
/* CHANGED: 0.76rem → 0.88rem */
.cap-nm{font-weight:600;font-size:0.88rem;color:var(--ink);margin-bottom:3px}
/* CHANGED: 0.67rem → 0.80rem */
.cap-dc{font-size:0.80rem;color:var(--ink3);line-height:1.5}

/* ─ Result card ─ */
.result-area{animation:fade-in 0.35s ease both}
.res-card{
  background:var(--s0);border:1px solid var(--br);border-radius:var(--rr2);
  overflow:hidden;box-shadow:var(--sh2);margin-bottom:16px;
}
.res-head{
  padding:13px 18px;border-bottom:1px solid var(--br);
  background:linear-gradient(to right,var(--a3),var(--s0));
  display:flex;align-items:center;gap:9px;flex-wrap:wrap;
}
.res-head-ic{font-size:0.85rem}
.res-head-lbl{font-family:var(--fm);font-size:0.58rem;letter-spacing:0.12em;text-transform:uppercase;color:var(--a)}
.res-badges{margin-left:auto;display:flex;gap:5px;flex-wrap:wrap;align-items:center}
.badge{font-family:var(--fm);font-size:0.53rem;padding:2px 8px;border-radius:20px;letter-spacing:0.04em}
.b-ok{background:var(--g2);color:var(--g);border:1px solid rgba(22,101,52,0.2)}
.b-warn{background:var(--r2);color:var(--r);border:1px solid rgba(185,28,28,0.2)}
.b-score{background:var(--b2);color:var(--b);border:1px solid rgba(26,80,160,0.18)}
.b-run{background:var(--s2);color:var(--ink3);border:1px solid var(--br)}
.b-hi{background:var(--t2);color:var(--t);border:1px solid rgba(10,122,108,0.2)}
.res-sec{padding:13px 18px;border-bottom:1px solid var(--br)}
.res-sec:last-child{border-bottom:none}
.sec-lbl{
  font-family:var(--fm);font-size:0.54rem;letter-spacing:0.12em;text-transform:uppercase;
  color:var(--ink3);margin-bottom:8px;display:flex;align-items:center;gap:7px;
}
.sec-lbl::before{content:'';width:3px;height:3px;border-radius:50%;background:var(--a);flex-shrink:0}
/* CHANGED: 0.87rem → 1.0rem */
.impression{font-size:1.0rem;line-height:1.85;color:var(--ink)}
/* CHANGED: 0.81rem → 0.94rem */
.plain-eng{
  font-size:0.94rem;line-height:1.8;color:var(--ink2);
  border-left:2.5px solid var(--a);background:var(--a5);
  border-radius:0 7px 7px 0;padding:11px 14px;
}
.tag-row{display:flex;flex-wrap:wrap;gap:5px}
.tag-a{font-family:var(--fm);font-size:0.59rem;padding:3px 8px;border-radius:20px;background:var(--a3);border:1px solid rgba(212,98,10,0.16);color:var(--a)}
.tag-b{font-family:var(--fm);font-size:0.59rem;padding:3px 8px;border-radius:20px;background:var(--b2);border:1px solid rgba(26,80,160,0.14);color:var(--b)}
/* CHANGED: 0.59rem → 0.72rem */
.meta-row{display:flex;gap:12px;flex-wrap:wrap;font-family:var(--fm);font-size:0.72rem;color:var(--ink3)}
.meta-v{color:var(--ink2)}
.kf-list{list-style:none;display:flex;flex-direction:column;gap:5px}
/* CHANGED: 0.81rem → 0.94rem */
.kf-list li{display:flex;align-items:flex-start;gap:8px;font-size:0.94rem;color:var(--ink2);line-height:1.6}
.kf-list li::before{content:'';display:block;flex-shrink:0;width:4px;height:4px;border-radius:50%;background:var(--a);margin-top:8px}

/* Error */
.err-card{
  background:var(--r2);border:1px solid rgba(185,28,28,0.18);border-radius:var(--rr);
  padding:14px 16px;margin-bottom:16px;
}
.err-ttl{font-family:var(--fm);font-size:0.57rem;color:var(--r);letter-spacing:0.1em;text-transform:uppercase;margin-bottom:5px}
/* CHANGED: 0.81rem → 0.94rem */
.err-msg{font-size:0.94rem;color:var(--ink2);line-height:1.6}
.err-hint{font-size:0.67rem;color:var(--ink3);margin-top:6px;font-family:var(--fm)}

/* ─ Chat pane ─ */
.chat-pane{
  width:0;flex-shrink:0;background:var(--s0);border-left:1px solid var(--br);
  display:flex;flex-direction:column;overflow:hidden;
  transition:width 0.28s cubic-bezier(0.4,0,0.2,1);
}
.chat-pane.open{width:390px}

.chat-topbar{
  padding:12px 16px;border-bottom:1px solid var(--br);
  background:linear-gradient(to right,var(--t2),var(--s0));
  display:flex;align-items:center;gap:8px;flex-shrink:0;
}
.chat-tb-ic{font-size:0.85rem}
.chat-tb-lbl{font-family:var(--fm);font-size:0.59rem;letter-spacing:0.12em;text-transform:uppercase;color:var(--t)}
.btn-close-chat{
  margin-left:auto;width:24px;height:24px;background:none;
  border:1px solid var(--br);border-radius:6px;cursor:pointer;
  display:flex;align-items:center;justify-content:center;color:var(--ink3);
  font-size:10px;transition:all var(--tr);
}
.btn-close-chat:hover{background:var(--s2);border-color:var(--br2);color:var(--ink)}

.chat-msgs{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:12px}
.chat-msgs::-webkit-scrollbar{width:3px}
.chat-msgs::-webkit-scrollbar-thumb{background:var(--br2);border-radius:3px}

/* Chat empty */
.chat-empty{
  flex:1;display:flex;flex-direction:column;
  align-items:center;justify-content:center;text-align:center;padding:20px;
}
.chat-empty-ic{font-size:2.4rem;margin-bottom:12px;opacity:0.45}
/* CHANGED: 0.77rem → 0.90rem */
.chat-empty-txt{font-size:0.90rem;color:var(--ink3);line-height:1.7;max-width:220px}

/* Messages */
.cmsg{display:flex;gap:8px;animation:fade-in 0.22s ease both}
.cmsg.user{flex-direction:row-reverse}
.cav{
  width:27px;height:27px;border-radius:8px;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;font-size:0.78rem;margin-top:2px;
}
.cmsg.user .cav{background:linear-gradient(135deg,var(--a),var(--a2));box-shadow:0 2px 8px rgba(212,98,10,0.22)}
.cmsg.ai .cav{background:var(--t2);border:1px solid rgba(10,122,108,0.18)}
.cbody{max-width:280px}
.cmsg.user .cbody{display:flex;flex-direction:column;align-items:flex-end}
/* CHANGED: 0.8rem → 0.93rem */
.cbubble{
  background:var(--s2);border:1px solid var(--br);
  border-radius:10px 10px 3px 10px;padding:9px 12px;
  font-size:0.93rem;line-height:1.6;color:var(--ink);
}
.cmsg.user .cbubble{
  background:var(--a3);border-color:rgba(212,98,10,0.16);
  border-radius:10px 10px 10px 3px;
}
.cai-card{
  background:var(--s0);border:1px solid var(--br);border-radius:10px 10px 10px 3px;
  overflow:hidden;box-shadow:0 1px 4px rgba(24,20,14,0.06);
}
.cai-hd{
  padding:7px 11px;background:var(--s2);border-bottom:1px solid var(--br);
  display:flex;align-items:center;gap:6px;
}
.cai-type{font-family:var(--fm);font-size:0.54rem;letter-spacing:0.1em;text-transform:uppercase;color:var(--t)}
/* CHANGED: 0.79rem → 0.92rem */
.cai-body{padding:9px 11px;font-size:0.92rem;line-height:1.7;color:var(--ink2);white-space:pre-line}
.chint{font-size:0.62rem;color:var(--ink3);font-family:var(--fm);margin-top:4px;padding:0 3px}

/* Thinking */
.thinking{display:flex;gap:8px;animation:fade-in 0.22s ease both}
.think-wrap{
  padding:9px 13px;background:var(--s0);border:1px solid var(--br);
  border-radius:10px 10px 10px 3px;display:flex;gap:4px;align-items:center;
  box-shadow:0 1px 4px rgba(24,20,14,0.05);
}
.dot{width:5px;height:5px;border-radius:50%;background:var(--t);animation:bop 1.2s ease-in-out infinite}
.dot:nth-child(2){animation-delay:0.15s;background:var(--a)}
.dot:nth-child(3){animation-delay:0.3s;background:var(--b)}
@keyframes bop{0%,60%,100%{transform:translateY(0);opacity:0.3}30%{transform:translateY(-5px);opacity:1}}

/* Chat input bar */
.chat-bar{
  padding:11px 13px 14px;border-top:1px solid var(--br);
  background:rgba(248,247,244,0.95);backdrop-filter:blur(12px);flex-shrink:0;
}
.chat-bar-inner{
  display:flex;gap:8px;align-items:flex-end;
  background:var(--s0);border:1px solid var(--br);
  border-radius:14px;padding:8px 11px;transition:all var(--tr);
  box-shadow:0 1px 4px rgba(24,20,14,0.06);
}
.chat-bar-inner:focus-within{border-color:var(--t);box-shadow:0 0 0 3px var(--t3)}
/* CHANGED: 0.81rem → 0.93rem */
.chat-ta{
  flex:1;background:none;border:none;outline:none;color:var(--ink);
  font-family:var(--fb);font-size:0.93rem;line-height:1.5;
  resize:none;max-height:96px;min-height:20px;
}
.chat-ta::placeholder{color:var(--ink4)}
.btn-send{
  width:29px;height:29px;background:var(--t);border:none;border-radius:8px;
  cursor:pointer;display:flex;align-items:center;justify-content:center;
  color:#fff;font-size:0.78rem;transition:all var(--tr);flex-shrink:0;
}
.btn-send:hover{transform:scale(1.08);box-shadow:0 3px 10px rgba(10,122,108,0.28)}
.btn-send:disabled{opacity:0.3;cursor:not-allowed;transform:none;box-shadow:none}

/* ─ Rename modal ─ */
.modal-overlay{
  position:fixed;inset:0;z-index:2000;background:rgba(24,20,14,0.38);
  display:flex;align-items:center;justify-content:center;
  backdrop-filter:blur(6px);animation:fade-in 0.15s ease;
}
.modal-box{
  background:var(--s0);border:1px solid var(--br2);border-radius:var(--rr2);
  padding:22px;width:340px;box-shadow:var(--sh3);animation:fade-in 0.18s ease;
}
.modal-ttl{font-family:var(--fd);font-size:0.95rem;font-weight:500;color:var(--ink);margin-bottom:3px}
.modal-sub{font-size:0.72rem;color:var(--ink3);margin-bottom:14px}
.modal-inp{
  width:100%;background:var(--s1);border:1px solid var(--br2);border-radius:8px;
  color:var(--ink);font-family:var(--fm);font-size:0.78rem;padding:9px 12px;
  outline:none;transition:all var(--tr);margin-bottom:12px;
}
.modal-inp:focus{border-color:var(--a);box-shadow:0 0 0 3px var(--a4)}
.modal-acts{display:flex;gap:8px;justify-content:flex-end}
.btn-mc{padding:7px 14px;background:none;border:1px solid var(--br);border-radius:7px;color:var(--ink2);font-family:var(--fb);font-size:0.72rem;font-weight:500;cursor:pointer;transition:all var(--tr)}
.btn-mc:hover{border-color:var(--br2);color:var(--ink)}
.btn-ms{padding:7px 16px;background:var(--a);border:none;border-radius:7px;color:#fff;font-family:var(--fb);font-size:0.72rem;font-weight:600;cursor:pointer;transition:all var(--tr)}
.btn-ms:hover{background:var(--a2);transform:translateY(-1px)}

/* Toast */
.toast{
  position:fixed;bottom:20px;left:50%;transform:translateX(-50%) translateY(12px);
  background:var(--ink);color:rgba(255,255,255,0.92);font-family:var(--fm);font-size:0.68rem;
  padding:8px 16px;border-radius:8px;z-index:9999;opacity:0;
  transition:all 0.24s ease;pointer-events:none;letter-spacing:0.03em;
  box-shadow:0 4px 18px rgba(24,20,14,0.22);
}
.toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
.toast.ok{background:var(--t)}
.toast.bad{background:var(--r)}

/* Scrollbar global */
::-webkit-scrollbar{width:4px;height:4px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--br2);border-radius:4px}

@media(max-width:820px){
  .cap-row{grid-template-columns:1fr 1fr}
  .analysis-pane{padding:18px 16px}
}
</style>
</head>
<body>
<div class="shell">

<!-- ═══════════════ SIDEBAR ═══════════════ -->
<aside class="sidebar" id="sidebar">
  <div class="logo-strip">
    <div class="logo-gem">🫁</div>
    <div class="logo-text">
      <div class="app-name">Chest<em>X-ray</em></div>
      <div class="app-sub">Intelligence</div>
    </div>
    <span class="logo-pill">Research</span>
  </div>

  <div class="input-wrap">
    <!-- Upload -->
    <div>
      <div class="field-lbl">Medical Image</div>
      <div class="drop-zone" id="dropZone">
        <input type="file" id="fileInput" accept="image/*">
        <div id="dzContent">
          <div class="dz-icon">🩺</div>
          <div class="dz-title">Drop or click to upload</div>
          <div class="dz-sub">PNG · JPEG · Medical Image</div>
        </div>
      </div>
      <div class="img-preview" id="imgPreview">
        <img id="previewImg" src="" alt="">
        <div class="img-preview-bar"><div class="img-preview-name" id="previewFname"></div></div>
      </div>
      <div class="img-btns" id="imgBtns" style="display:none">
        <button class="btn-img" onclick="triggerFile()">↻ Replace</button>
        <button class="btn-img rm" onclick="clearImg()">✕ Remove</button>
      </div>
    </div>

    <!-- Findings -->
    <div>
      <div class="field-lbl">Findings / Question</div>
      <textarea class="findings-ta" id="findingsTa"
        placeholder="Enter chest X-ray findings or ask a question…&#10;e.g. what is bilateral effusion?"></textarea>
    </div>

    <!-- Buttons -->
    <div class="cta-row">
      <button class="btn-analyze" id="btnAnalyze" onclick="doAnalyze()">
        <span id="btnIc">🔬</span><span id="btnLbl"> Analyze</span>
      </button>
      <button class="btn-new-res" id="btnNewRes" onclick="doNewResponse()">
        ↺ New Response
      </button>
    </div>
    <div class="prog" id="progBar"><div class="prog-fill"></div></div>
  </div>

  <!-- Session history -->
  <div class="sess-hdr">
    <div class="field-lbl" style="flex:1;margin-bottom:0">Session History</div>
    <button class="btn-clr-all" onclick="clearAllSess()">Clear all</button>
  </div>
  <div class="sess-scroll" id="sessScroll">
    <div class="sess-empty" id="sessEmpty">No sessions yet.<br>Submit an image or<br>findings to begin.</div>
  </div>
</aside>

<!-- ═══════════════ MAIN ═══════════════ -->
<div class="main">

  <!-- Top bar -->
  <div class="topbar">
    <button class="tb-toggle" onclick="toggleSidebar()">
      <span></span><span></span><span></span>
    </button>
    <div class="tb-headline">Chest<em>X-Ray</em> RAG </div>
    <div class="tb-right">
      <button class="btn-chat-toggle" id="btnChatToggle" onclick="toggleChat()">
        💬 Open Chat
      </button>
      <div class="online-chip">
        <div class="online-dot"></div>
        <span class="online-lbl">Online</span>
      </div>
    </div>
  </div>

  <div class="content-row">

    <!-- Analysis pane -->
    <div class="analysis-pane" id="analysisPane">
      <!-- Welcome -->
      <div class="welcome-view" id="welcomeView">
        <span class="welcome-badge">🫁 AI · RAG · Research</span>
        <div class="welcome-blob">🫁</div>
        <h1 class="welcome-h1">Chest<em>X-ray</em><br>Intelligence</h1>
        <p class="welcome-p">Upload a medical image, enter findings or a question, or both.<br>Powered by 4-agent AI with RadLex knowledge grounding.</p>

        <div class="about-card">
          <div class="about-head" id="aboutHead" onclick="toggleAbout()">
            <div class="about-head-l">
              <span class="about-head-icon">ℹ️</span>
              <span class="about-head-title">About This</span>
            </div>
            <div class="about-chevron up" id="aboutChev">▾</div>
          </div>
          <div class="about-body" id="aboutBody">
           This project builds a Retrieval-Augmented Generation (RAG) pipeline using an open-source ecosystem. It employs a specialized embedding model for semantic indexing, Qdrant as a self-hosted vector database for similarity-based retrieval, and LangChain to orchestrate the retrieval workflow.
            <div class="stack-row">
              <span class="stack-chip">3,035 indexed X-rays</span>
              <span class="stack-chip">39,753 RadLex terms</span>
              <span class="stack-chip">4 AI agents</span>
            </div>
          </div>
        </div>

        <div class="cap-row">
          <div class="cap"><div class="cap-ic">🔍</div><div class="cap-nm">Visual Retrieval</div><div class="cap-dc">searches 3,035 indexed X-rays for similar cases</div></div>
          <div class="cap"><div class="cap-ic">📄</div><div class="cap-nm">Text Analysis</div><div class="cap-dc">cross-encoder reranking of reports</div></div>
          <div class="cap"><div class="cap-ic">🧠</div><div class="cap-nm">Knowledge</div><div class="cap-dc">RadLex ontology via scispaCy for clinical accuracy</div></div>
        </div>
      </div>

      <!-- Results injected here -->
      <div id="resultArea"></div>
    </div>

    <!-- Chat pane (slides in) -->
    <div class="chat-pane" id="chatPane">
      <div class="chat-topbar">
        <span class="chat-tb-ic">💬</span>
        <span class="chat-tb-lbl">Chat with Results</span>
        <button class="btn-close-chat" onclick="toggleChat()">✕</button>
      </div>
      <div class="chat-msgs" id="chatMsgs">
        <div class="chat-empty" id="chatEmpty">
          <div class="chat-empty-ic">🔬</div>
          <div class="chat-empty-txt">Run an analysis first, then ask me anything about the findings.</div>
        </div>
      </div>
      <div class="chat-bar">
        <div class="chat-bar-inner">
          <textarea class="chat-ta" id="chatTa" placeholder="Ask about findings…" rows="1"></textarea>
          <button class="btn-send" id="btnSend" onclick="sendChat()">➤</button>
        </div>
      </div>
    </div>

  </div>
</div>

</div><!-- /shell -->

<!-- Rename modal -->
<div class="modal-overlay" id="renameOverlay" style="display:none" onclick="closeModal(event)">
  <div class="modal-box">
    <div class="modal-ttl">Rename Session</div>
    <div class="modal-sub">Give this session a memorable name</div>
    <input class="modal-inp" id="modalInp" maxlength="60" placeholder="e.g. Patient scan — March 2026">
    <div class="modal-acts">
      <button class="btn-mc" onclick="closeModal()">Cancel</button>
      <button class="btn-ms" onclick="saveRename()">Save</button>
    </div>
  </div>
</div>

<!-- Toast -->
<div class="toast" id="toast"></div>

<script>
// ═══ STATE ═══════════════════════════════════════════════════════════════════
let selFile      = null;
let isBusy       = false;
let lastResult   = null;
let chatOpen     = false;
let sidebarShown = true;
let activeSessId = null;
let renameTarget = null;
let sessions     = [];
// session: { id, label, ts, lastResult, resultHTML, chatLog:[{role,html}] }

// ═══ DOM REFS ════════════════════════════════════════════════════════════════
const sidebar      = document.getElementById('sidebar');
const dropZone     = document.getElementById('dropZone');
const fileInput    = document.getElementById('fileInput');
const dzContent    = document.getElementById('dzContent');
const imgPreview   = document.getElementById('imgPreview');
const previewImg   = document.getElementById('previewImg');
const previewFname = document.getElementById('previewFname');
const imgBtns      = document.getElementById('imgBtns');
const findingsTa   = document.getElementById('findingsTa');
const btnAnalyze   = document.getElementById('btnAnalyze');
const progBar      = document.getElementById('progBar');
const sessScroll   = document.getElementById('sessScroll');
const welcomeView  = document.getElementById('welcomeView');
const resultArea   = document.getElementById('resultArea');
const chatPane     = document.getElementById('chatPane');
const chatMsgs     = document.getElementById('chatMsgs');
const chatTa       = document.getElementById('chatTa');
const btnSend      = document.getElementById('btnSend');
const btnChatToggle= document.getElementById('btnChatToggle');
const renameOverlay= document.getElementById('renameOverlay');
const modalInp     = document.getElementById('modalInp');

// ═══ SIDEBAR ═════════════════════════════════════════════════════════════════
function toggleSidebar() {
  sidebarShown = !sidebarShown;
  sidebar.classList.toggle('closed', !sidebarShown);
}

// ═══ ABOUT ACCORDION ═════════════════════════════════════════════════════════
function toggleAbout() {
  const b = document.getElementById('aboutBody');
  const c = document.getElementById('aboutChev');
  const vis = b.style.display !== 'none' && b.style.display !== '';
  // default is visible; toggle
  b.style.display = vis ? 'none' : 'block';
  c.classList.toggle('up', !vis);
}

// ═══ IMAGE HANDLING ═══════════════════════════════════════════════════════════
fileInput.addEventListener('change', e => { if (e.target.files[0]) setFile(e.target.files[0]); });
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('on'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('on'));
dropZone.addEventListener('drop', e => {
  e.preventDefault(); dropZone.classList.remove('on');
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith('image/')) setFile(f);
});
function setFile(f) {
  selFile = f;
  previewImg.src = URL.createObjectURL(f);
  previewFname.textContent = f.name;
  dzContent.style.display = 'none';
  imgPreview.style.display = 'block';
  imgBtns.style.display = 'flex';
}
function clearImg() {
  selFile = null; fileInput.value = '';
  imgPreview.style.display = 'none';
  imgBtns.style.display = 'none';
  dzContent.style.display = 'block';
  showToast('Image removed');
}
function triggerFile() { fileInput.click(); }

// ═══ CHAT TOGGLE ══════════════════════════════════════════════════════════════
function toggleChat() {
  chatOpen = !chatOpen;
  chatPane.classList.toggle('open', chatOpen);
  btnChatToggle.textContent = chatOpen ? '✕ Close Chat' : '💬 Open Chat';
  btnChatToggle.classList.toggle('close-mode', chatOpen);
  if (chatOpen) setTimeout(() => chatMsgs.scrollTop = chatMsgs.scrollHeight, 300);
}

// ═══ SESSION MANAGEMENT ═══════════════════════════════════════════════════════
function mkSess(label) {
  const s = {
    id: 'S' + Date.now(),
    label: label || 'New Session',
    ts: new Date().toLocaleTimeString([], { hour:'2-digit', minute:'2-digit' }),
    lastResult: null,
    resultHTML: '',
    chatLog: [],
  };
  sessions.unshift(s);
  return s;
}
function getActive() { return sessions.find(s => s.id === activeSessId) || null; }

function renderSessions() {
  sessScroll.innerHTML = '';
  if (!sessions.length) {
    const el = document.createElement('div');
    el.className = 'sess-empty'; el.id = 'sessEmpty';
    el.innerHTML = 'No sessions yet.<br>Submit an image or<br>findings to begin.';
    sessScroll.appendChild(el); return;
  }
  sessions.forEach(s => {
    const d = document.createElement('div');
    d.className = 'sess-card' + (s.id === activeSessId ? ' active' : '');
    d.dataset.id = s.id;
    const msgCount = s.chatLog.filter(m => m.role === 'user').length;
    d.innerHTML = `
      <div class="sess-row1">
        <span class="sess-name">${escH(s.label)}</span>
        <div class="sess-actions">
          <button class="sess-btn" title="Rename" onclick="event.stopPropagation();openRename('${s.id}')">✏</button>
          <button class="sess-btn del" title="Delete" onclick="event.stopPropagation();delSess('${s.id}')">✕</button>
        </div>
      </div>
      <div class="sess-snip">${escH(s.label.slice(0,50))}</div>
      <div class="sess-ts">${s.ts}${msgCount ? ' · ' + msgCount + ' msg' : ''}</div>`;
    d.addEventListener('click', () => restoreSess(s.id));
    sessScroll.appendChild(d);
  });
}

// FIX: restoreSess correctly restores lastResult, resultHTML,
// hides/shows welcomeView, and rebuilds the chat log for that session.
function restoreSess(id) {
  if (isBusy) { showToast('Wait for current task', 'bad'); return; }

  const s = sessions.find(x => x.id === id);
  if (!s) return;

  // Update active session
  activeSessId = id;

  // Restore the global lastResult so chat has the right context
  lastResult = s.lastResult || null;

  // Always explicitly set both elements to avoid stale display states
  if (s.resultHTML) {
    welcomeView.style.display = 'none';
    resultArea.innerHTML = s.resultHTML;
  } else {
    welcomeView.style.display = 'flex';
    resultArea.innerHTML = '';
  }

  // Rebuild the chat panel with this session's chat history
  rebuildChat(s);

  // Re-render sidebar to update active highlight
  renderSessions();
}

function rebuildChat(s) {
  chatMsgs.innerHTML = '';
  if (!s.chatLog.length) {
    const el = document.createElement('div'); el.className = 'chat-empty'; el.id = 'chatEmpty';
    // Show a context-aware placeholder: if session has a result, invite questions
    if (s.lastResult) {
      el.innerHTML = '<div class="chat-empty-ic">✅</div><div class="chat-empty-txt">Analysis loaded. Ask me anything about these findings.</div>';
    } else {
      el.innerHTML = '<div class="chat-empty-ic">🔬</div><div class="chat-empty-txt">Run an analysis first, then ask me anything about the findings.</div>';
    }
    chatMsgs.appendChild(el); return;
  }
  s.chatLog.forEach(m => {
    const d = document.createElement('div'); d.innerHTML = m.html;
    if (d.firstElementChild) chatMsgs.appendChild(d.firstElementChild);
  });
  setTimeout(() => chatMsgs.scrollTop = chatMsgs.scrollHeight, 40);
}

function saveChatMsg(role, html) {
  const s = getActive(); if (!s) return;
  s.chatLog.push({ role, html });
}

function delSess(id) {
  const idx = sessions.findIndex(s => s.id === id);
  if (idx > -1) sessions.splice(idx, 1);
  if (activeSessId === id) {
    activeSessId = null; lastResult = null;
    resultArea.innerHTML = '';
    welcomeView.style.display = 'flex';
    resetChatPanel();
    // Auto-switch to the most recent remaining session
    if (sessions.length) restoreSess(sessions[0].id);
  }
  renderSessions(); showToast('Session deleted');
}
function clearAllSess() {
  if (!sessions.length) { showToast('Nothing to clear'); return; }
  sessions = []; activeSessId = null; lastResult = null;
  resultArea.innerHTML = ''; welcomeView.style.display = 'flex';
  resetChatPanel(); findingsTa.value = ''; clearImg();
  renderSessions(); showToast('All cleared');
}
function resetChatPanel() {
  chatMsgs.innerHTML = '';
  const el = document.createElement('div'); el.className = 'chat-empty'; el.id = 'chatEmpty';
  el.innerHTML = '<div class="chat-empty-ic">🔬</div><div class="chat-empty-txt">Run an analysis first, then ask me anything about the findings.</div>';
  chatMsgs.appendChild(el);
}

// ═══ ANALYZE ══════════════════════════════════════════════════════════════════
async function doAnalyze() {
  const txt = findingsTa.value.trim();
  if (!selFile && !txt) { showToast('Upload an image or enter findings first', 'bad'); return; }
  if (isBusy) return;

  const sess = mkSess('Analyzing…');
  activeSessId = sess.id;
  renderSessions();

  const fd = new FormData();
  if (selFile) fd.append('image', selFile);
  if (txt)     fd.append('report', txt);

  setBusy(true);
  welcomeView.style.display = 'none';
  resultArea.innerHTML = `<div style="padding:50px;text-align:center;color:var(--ink3);font-family:var(--fm);font-size:0.72rem;letter-spacing:0.1em;">PROCESSING ANALYSIS…</div>`;

  try {
    const res  = await fetch('/analyze', { method:'POST', body: fd });
    const data = await res.json();
    if (data.error) {
      const html = buildErrHTML(data.error, data.hint || '');
      resultArea.innerHTML = html; sess.resultHTML = html;
      sess.label = 'Error — ' + data.error.slice(0, 32);
    } else {
      lastResult = data; sess.lastResult = data;
      const html = buildResultHTML(data);
      resultArea.innerHTML = html; sess.resultHTML = html;
      sess.label = (data.impression || 'Analysis').slice(0, 44) + (data.impression?.length > 44 ? '…' : '');
      // Auto-open chat
      if (!chatOpen) toggleChat();
      // Reset chat for new session
      sess.chatLog = [];
      chatMsgs.innerHTML = '';
      const el = document.createElement('div'); el.className = 'chat-empty'; el.id = 'chatEmpty';
      el.innerHTML = '<div class="chat-empty-ic">✅</div><div class="chat-empty-txt">Analysis complete! Ask me anything about the findings.</div>';
      chatMsgs.appendChild(el);
      showToast('Analysis complete — chat is now open', 'ok');
    }
    renderSessions();
  } catch {
    const html = buildErrHTML('Connection failed. Is the server running?', '');
    resultArea.innerHTML = html; sess.resultHTML = html; sess.label = 'Connection error';
    renderSessions();
  }
  finally { setBusy(false); }
}

// ═══ NEW RESPONSE (resets UI for fresh input, does NOT wipe session history) ═══
function doNewResponse() {
  if (isBusy) return;
  // Deactivate current session so next Analyze creates a brand new one
  activeSessId = null;
  lastResult = null;
  // Clear UI and show welcome screen
  resultArea.innerHTML = '';
  welcomeView.style.display = 'flex';
  // Clear inputs
  findingsTa.value = '';
  clearImg();
  // Reset chat panel
  resetChatPanel();
  // Re-render sidebar (no active highlight now)
  renderSessions();
  showToast('Ready for new response');
}

// ═══ CHAT ══════════════════════════════════════════════════════════════════════
btnSend.addEventListener('click', sendChat);
chatTa.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); } });
chatTa.addEventListener('input', () => { chatTa.style.height = 'auto'; chatTa.style.height = Math.min(chatTa.scrollHeight, 96) + 'px'; });

const IMG_PAT = [/\bimage\b/i,/\bx.?ray\b/i,/\bscan\b/i,/\bphoto\b/i,/\bpicture\b/i,/\bupload(ed)?\b/i,/based on (the|this|my)\b/i,/\banalyse (this|the|my)\b/i,/\banalyze (this|the|my)\b/i,/\bwhat (do|does|can) (you|i) see\b/i];
function refersImg(q){ return IMG_PAT.some(p => p.test(q)); }

async function sendChat() {
  const q = chatTa.value.trim();
  if (!q || isBusy) return;

  if (!activeSessId) { const s = mkSess('Chat'); activeSessId = s.id; renderSessions(); }

  // Guard: references image but nothing analyzed yet
  if (refersImg(q) && !lastResult) {
    chatTa.value = ''; chatTa.style.height = 'auto';
    const ce = document.getElementById('chatEmpty'); if (ce) ce.remove();
    const uH = buildUserMsgHTML(q);
    const aH = buildAIMsgHTML(
      'It looks like you\'re asking about an image, but no analysis has been run yet.\n\nTo get started:\n• 📤 Upload a medical image in the left panel\n• 📝 Or enter your radiology findings / question\n• Then click Analyze\n\nOnce done, I\'ll explain everything here!',
      'note'
    );
    saveChatMsg('user', uH); saveChatMsg('ai', aH);
    injectMsg(uH); injectMsg(aH);
    return;
  }

  chatTa.value = ''; chatTa.style.height = 'auto';
  const ce = document.getElementById('chatEmpty'); if (ce) ce.remove();
  setBusy(true);
  const uH = buildUserMsgHTML(q);
  saveChatMsg('user', uH); injectMsg(uH);
  const think = injectThinking();

  try {
    const res = await fetch('/chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ question:q, context:lastResult })
    });
    const data = await res.json();
    think.remove();
    const aH = data.error
      ? buildAIMsgHTML('Error: ' + data.error, 'error')
      : buildAIMsgHTML(data.answer, data.type || 'followup');
    saveChatMsg('ai', aH); injectMsg(aH);
  } catch {
    think.remove();
    const aH = buildAIMsgHTML('Connection failed. Please try again.', 'error');
    saveChatMsg('ai', aH); injectMsg(aH);
  }
  finally { setBusy(false); }
}

// ═══ RENAME ════════════════════════════════════════════════════════════════════
function openRename(id) {
  renameTarget = id;
  const s = sessions.find(x => x.id === id);
  modalInp.value = s ? s.label : '';
  renameOverlay.style.display = 'flex';
  setTimeout(() => { modalInp.focus(); modalInp.select(); }, 40);
}
function closeModal(e) {
  if (e && e.target !== renameOverlay) return;
  renameOverlay.style.display = 'none'; renameTarget = null;
}
modalInp.addEventListener('keydown', e => { if (e.key==='Enter') saveRename(); if (e.key==='Escape') closeModal(); });
function saveRename() {
  if (!renameTarget) return;
  const lbl = modalInp.value.trim(); if (!lbl) return;
  const s = sessions.find(x => x.id === renameTarget);
  if (s) { s.label = lbl; renderSessions(); }
  renameOverlay.style.display = 'none'; renameTarget = null;
  showToast('Renamed', 'ok');
}

// ═══ HELPERS ══════════════════════════════════════════════════════════════════
function setBusy(on) {
  isBusy = on;
  btnAnalyze.disabled = on; btnSend.disabled = on;
  progBar.style.display = on ? 'block' : 'none';
  document.getElementById('btnLbl').textContent = on ? ' Analyzing…' : ' Analyze';
  document.getElementById('btnIc').textContent  = on ? '⏳' : '🔬';
}
function injectMsg(html) {
  const d = document.createElement('div'); d.innerHTML = html;
  if (d.firstElementChild) { chatMsgs.appendChild(d.firstElementChild); chatMsgs.scrollTop = chatMsgs.scrollHeight; }
}
function injectThinking() {
  const d = document.createElement('div'); d.className = 'thinking';
  d.innerHTML = '<div class="cav" style="background:var(--t2);border:1px solid rgba(10,122,108,0.18);">🫁</div><div class="think-wrap"><div class="dot"></div><div class="dot"></div><div class="dot"></div></div>';
  chatMsgs.appendChild(d); chatMsgs.scrollTop = chatMsgs.scrollHeight; return d;
}

// ═══ HTML BUILDERS ════════════════════════════════════════════════════════════
function buildResultHTML(d) {
  const fb  = d.is_faithful ? '<span class="badge b-ok">✓ Faithful</span>' : '<span class="badge b-warn">⚠ Review</span>';
  const sb  = d.faith_score ? '<span class="badge b-score">' + d.faith_score + '</span>' : '';
  const rb  = d.run_id      ? '<span class="badge b-run">Run ' + d.run_id.slice(0,8) + '</span>' : '';
  const cb  = d.confidence === 'HIGH' ? '<span class="badge b-hi">HIGH</span>' : '';
  const ents = (d.entities||[]).map(e => '<span class="tag-a">' + escH(e) + '</span>').join('');
  const cons = (d.concepts||[]).map(c => '<span class="tag-b">' + escH(c) + '</span>').join('');
  const kf   = (d.key_findings||[]).map(f => '<li>' + escH(f) + '</li>').join('');
  return `<div class="result-area"><div class="res-card">
    <div class="res-head">
      <span class="res-head-ic">📋</span>
      <span class="res-head-lbl">Clinical Impression</span>
      <div class="res-badges">${fb}${cb}${sb}${rb}</div>
    </div>
    <div class="res-sec"><div class="sec-lbl">Impression</div><div class="impression">${escH(d.impression)}</div></div>
    ${d.plain_english ? '<div class="res-sec"><div class="sec-lbl">Plain Language</div><div class="plain-eng">' + escH(d.plain_english) + '</div></div>' : ''}
    ${kf ? '<div class="res-sec"><div class="sec-lbl">Key Findings</div><ul class="kf-list">' + kf + '</ul></div>' : ''}
    ${ents ? '<div class="res-sec"><div class="sec-lbl">Extracted Entities</div><div class="tag-row">' + ents + '</div></div>' : ''}
    ${cons ? '<div class="res-sec"><div class="sec-lbl">RadLex Concepts</div><div class="tag-row">' + cons + '</div></div>' : ''}
    <div class="res-sec"><div class="meta-row">
      <span>⏱ <span class="meta-v">${escH(String(d.time_taken))}s</span></span>
      ${d.confidence ? '<span>📊 <span class="meta-v">' + escH(d.confidence) + '</span></span>' : ''}
    </div></div>
  </div></div>`;
}
function buildErrHTML(msg, hint) {
  return `<div class="err-card"><div class="err-ttl">Cannot Process Request</div><div class="err-msg">${escH(msg)}</div>${hint ? '<div class="err-hint">' + escH(hint) + '</div>' : ''}</div>`;
}
function buildUserMsgHTML(txt) {
  return `<div class="cmsg user"><div class="cav">👤</div><div class="cbody"><div class="cbubble">${escH(txt)}</div></div></div>`;
}
function buildAIMsgHTML(txt, type) {
  const isEdu  = type === 'education';
  const isSpec = type === 'specialist_only';
  const labels = {
    education:'Radiology Education', greeting:'CXR Specialist', error:'Error',
    note:'Note', specialist_only:'Chest X-Ray Specialist Only', followup:'CXR Response'
  };
  const icons = {
    education:'📖', greeting:'👋', error:'⚠️',
    note:'💡', specialist_only:'🩻', followup:'💬'
  };
  const lbl = labels[type] || 'CXR Response';
  const ic  = icons[type]  || '💬';
  const av  = isEdu ? '📚' : isSpec ? '🩻' : '🫁';
  const hdrStyle = isSpec ? 'background:linear-gradient(to right,var(--t2),var(--s0));' : '';
  const typStyle = isSpec ? 'color:var(--t);font-weight:600;' : '';
  const footer   = isEdu  ? '<div class="chint">💡 Ask about any chest X-ray term or finding</div>'
                 : isSpec ? '<div class="chint">🩻 I only answer chest X-ray radiology questions</div>'
                 : '';
  return `<div class="cmsg ai"><div class="cav" style="${isSpec ? 'background:var(--t2);border:1px solid rgba(10,122,108,0.2);' : ''}">${av}</div><div class="cbody"><div class="cai-card"><div class="cai-hd" style="${hdrStyle}"><span>${ic}</span><span class="cai-type" style="${typStyle}">${lbl}</span></div><div class="cai-body">${escH(txt)}</div></div>${footer}</div></div>`;
}

// Toast
function showToast(msg, type) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = 'toast show' + (type ? ' ' + type : '');
  clearTimeout(t._tt);
  t._tt = setTimeout(() => t.className = 'toast', 2500);
}
function escH(s) {
  if (!s) return '';
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

// Init
renderSessions();
</script>
</body>
</html>"""



# ── Error helper ──────────────────────────────────────────────────────────── #
def _clean_error(e):
    msg = str(e).lower()
    if "decommissioned" in msg or "model_decommissioned" in msg:
        return "AI model unavailable — it has been decommissioned. Please contact support."
    if "invalid_api_key" in msg or "authentication" in msg or "401" in msg:
        return "API key error — please check your GROQ_API_KEY in the .env file."
    if "rate_limit" in msg or "429" in msg:
        return "Rate limit reached — please wait a moment and try again."
    if "connection" in msg or "timeout" in msg or "network" in msg:
        return "Connection error — unable to reach the AI service. Please try again."
    if "400" in msg or "invalid_request" in msg:
        return "Request error — the AI model rejected this input. Please try again."
    if "500" in msg or "502" in msg or "503" in msg:
        return "AI service is temporarily unavailable. Please try again in a moment."
    return "Something went wrong with the AI service. Please try again."


# ── Routes ────────────────────────────────────────────────────────────────── #
@app.route("/")
def index():
    return Response(HTML, mimetype='text/html')


@app.route("/analyze", methods=["POST"])
def analyze():
    image_path = None
    tmp_path   = None
    try:
        pipe = get_pipeline()
        if "image" in request.files and request.files["image"].filename:
            img_file = request.files["image"]
            suffix = Path(img_file.filename).suffix or ".png"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            img_file.save(tmp.name)
            tmp_path = image_path = tmp.name

        report_text = request.form.get("report", "").strip() or None
        if not image_path and not report_text:
            return jsonify({"error": "Please provide an image or report text."}), 400

        result     = pipe.run(image_path=image_path, report_text=report_text)
        structured = result.structured_output or {}
        faith      = result.faithfulness

        return jsonify({
            "impression":    structured.get("impression", result.summary or ""),
            "plain_english": structured.get("plain_english", ""),
            "key_findings":  structured.get("key_findings", []),
            "confidence":    structured.get("confidence", ""),
            "is_faithful":   result.is_faithful,
            "faith_score":   f"{faith.combined_score:.3f}" if faith else None,
            "entities":      result.knowledge.extracted_entities[:8] if result.knowledge else [],
            "concepts":      result.knowledge.matched_concepts[:10]  if result.knowledge else [],
            "time_taken":    result.time_taken,
            "run_id":        result.run_id,
            "model":         result.model_versions.get("agent4", ""),
        })

    except Exception as e:
        err = str(e)
        if "IMAGE_NOT_CHEST_XRAY" in err:
            return jsonify({"error": "The uploaded image does not appear to be a chest X-ray.", "hint": "Please upload a standard PA or AP chest radiograph."}), 422
        if "NON_MEDICAL_INPUT" in err:
            return jsonify({"error": "The text provided is not a medical radiology report.", "hint": "Please enter radiology findings or chest X-ray observations."}), 422
        if "NON_MEDICAL_OUTPUT" in err:
            return jsonify({"error": "The generated response did not pass medical validation.", "hint": "Please try again with a valid chest X-ray image or report."}), 422
        return jsonify({"error": _clean_error(Exception(err))}), 500

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try: os.unlink(tmp_path)
            except: pass


@app.route("/chat", methods=["POST"])
def chat():
    data     = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    context  = data.get("context") or {}
    if not question:
        return jsonify({"error": "No question provided."}), 400

    from dotenv import load_dotenv
    load_dotenv()
    import os as _os
    from groq import Groq
    client = Groq(api_key=_os.getenv("GROQ_API_KEY", ""))
    q_lower = question.lower().strip(" !?.,'")

    # ── Shared chest-X-ray-only system identity ───────────────────────────── #
    _CXR_IDENTITY = (
        "You are a chest X-ray specialist and radiologist AI assistant. "
        "Your SOLE area of expertise is chest X-ray (CXR) interpretation — "
        "PA views, AP views, portable chest films, and related chest radiology reports. "
        "You are knowledgeable about: lungs, pleura, cardiac silhouette, mediastinum, "
        "trachea, hila, diaphragm, bony thorax, and all chest X-ray findings. "
        "You do NOT answer questions about CT scans, MRI, ultrasound, blood tests, "
        "general medicine, surgery, nutrition, mental health, or any topic outside "
        "chest X-ray radiology. "
        "If asked anything outside chest X-ray radiology, you MUST politely decline "
        "and say exactly: 'I am a chest X-ray specialist. I can only answer questions "
        "related to chest X-rays, chest radiology findings, and chest imaging. "
        "Please ask me about chest X-ray findings, terms, or your scan results.' "
        "Never break this rule regardless of how the question is phrased."
    )

    # ── CXR topic keywords — used to pre-screen questions ─────────────────── #
    _CXR_TOPICS = {
        "chest","lung","lungs","pleura","pleural","effusion","pneumothorax",
        "pneumonia","consolidation","atelectasis","opacity","infiltrate",
        "cardiomegaly","heart","cardiac","mediastinum","mediastinal","trachea",
        "bronchus","bronchi","hilar","hila","diaphragm","costophrenic","rib",
        "ribs","thorax","thoracic","cxr","x-ray","xray","radiograph","radiography",
        "bilateral","airspace","interstitial","ground glass","silhouette",
        "aorta","aortic","pericardial","emphysema","fibrosis","nodule","mass",
        "calcification","edema","vascular","pulmonary","pa view","ap view",
        "radiology","radlex","impression","findings","report","scan","imaging",
        "x ray","xray","film","plate","portable","upright","supine",
    }

    # ── Hard off-topic deflection (no LLM call needed) ────────────────────── #
    _OFF_TOPIC_DEFLECTION = (
        "I am a chest X-ray specialist. I can only answer questions related to "
        "chest X-rays, chest radiology findings, and chest imaging.\n\n"
        "Please ask me about:\n"
        "- Chest X-ray findings (e.g. pleural effusion, pneumothorax, consolidation)\n"
        "- How to read or interpret a chest X-ray\n"
        "- What a term in your chest radiology report means\n"
        "- Your chest X-ray analysis results"
    )

    def _is_cxr_topic(q: str) -> bool:
        """Return True if the question is plausibly about chest X-ray."""
        return any(kw in q for kw in _CXR_TOPICS)

    def _is_clearly_offtopic(q: str) -> bool:
        """Return True for questions that are clearly outside chest radiology."""
        off_topic_signals = [
            "weather","football","cricket","movie","music","song","recipe",
            "cook","coding","python","javascript","history","geography","capital",
            "president","prime minister","stock","bitcoin","crypto","game","sport",
            "diabetes","blood sugar","insulin","cancer treatment","chemotherapy",
            "surgery","mri brain","ct abdomen","ultrasound liver","kidney","bladder",
            "pregnancy","baby","mental health","depression","anxiety","covid vaccine",
            "blood pressure","cholesterol","diet","nutrition","weight","bmi",
            "joke","poem","essay","write","translate","language",
        ]
        return any(sig in q for sig in off_topic_signals)

    # ── Greetings ─────────────────────────────────────────────────────────── #
    _GREETINGS = {
        "hi","hello","hey","hii","helo","heya","howdy",
        "good morning","good afternoon","good evening","good night",
        "morning","afternoon","evening","what's up","whats up","sup","yo",
        "how are you","how are you doing","how do you do",
        "nice to meet you","pleased to meet you","greetings","salutations",
        "thanks","thank you","thankyou","ty","thx",
        "ok","okay","cool","great","awesome","nice",
        "bye","goodbye","see you","cya","take care",
    }
    is_greet = (
        q_lower in _GREETINGS
        or any(q_lower.startswith(g) for g in _GREETINGS)
        or (len(q_lower.split()) <= 3 and any(g in q_lower for g in _GREETINGS))
    )

    if is_greet:
        has_analysis = bool(context.get("impression"))
        greet_sys = (
            _CXR_IDENTITY + "\n\n"
            "When greeted, respond warmly and introduce yourself as a chest X-ray specialist. "
            "Keep it 2-3 sentences. No bullet points. "
            + ("A chest X-ray analysis is already loaded — offer to explain the findings."
               if has_analysis else
               "Invite the user to upload a chest X-ray image or paste a radiology report.")
        )
        try:
            resp = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role":"system","content":greet_sys},{"role":"user","content":question}],
                max_tokens=120, temperature=0.65,
            )
            return jsonify({"answer": resp.choices[0].message.content.strip(), "type": "greeting"})
        except Exception:
            return jsonify({
                "answer": (
                    "Hello! I am a chest X-ray specialist. I can interpret chest X-ray images "
                    "and reports, explain radiology findings, and answer any questions about "
                    "chest imaging. Upload a chest X-ray or ask me anything about chest radiology!"
                ),
                "type": "greeting",
            })

    # ── Hard off-topic: return immediately without calling LLM ────────────── #
    if _is_clearly_offtopic(q_lower):
        return jsonify({"answer": _OFF_TOPIC_DEFLECTION, "type": "specialist_only"})

    # ── Chest X-ray education questions ───────────────────────────────────── #
    _EDU_TRIGGERS = [
        "what is","what are","what does","what do","explain","define",
        "definition of","meaning of","tell me about","describe","how does","how do",
        "why is","why does","what causes","caused by","symptoms of","signs of",
        "difference between","types of","examples of","what happens",
    ]
    _CXR_TERMS = [
        "pleural effusion","pneumothorax","consolidation","atelectasis","cardiomegaly",
        "edema","pulmonary edema","opacity","infiltrate","nodule","mass","lesion",
        "fibrosis","emphysema","pneumonia","bilateral","unilateral","mediastinum",
        "mediastinal","hilar","silhouette","costophrenic","diaphragm","pleura",
        "trachea","bronchus","bronchi","alveoli","alveolar","ground glass",
        "interstitial","vascular","aorta","aortic","cardiac","pericardial",
        "radiology","radiograph","x-ray","xray","impression","findings","report",
        "lung","lungs","lobe","lobes","thorax","chest","calcification","cavitation",
        "metastasis","carcinoma","malignancy","benign","acute","chronic","effusion",
        "collapse","radlex","faithful","faithfulness","biomed","cxr","pa view",
        "ap view","portable","upright","supine","blunting","haziness","airspace",
    ]

    has_edu_trigger = any(q_lower.startswith(t) or t in q_lower for t in _EDU_TRIGGERS)
    has_cxr_term    = any(kw in q_lower for kw in _CXR_TERMS)
    is_education    = has_edu_trigger and (has_cxr_term or len(q_lower.split()) <= 6)

    if is_education:
        ctx_note = ""
        if context.get("impression"):
            all_terms = [t.lower() for t in (context.get("entities", []) + context.get("concepts", []))]
            if any(term in q_lower for term in all_terms):
                ctx_note = (
                    f"\n\nNOTE: This chest X-ray term appeared in the recent analysis. "
                    f"After your explanation, briefly relate it to: {context.get('impression','')[:200]}"
                )

        edu_sys = (
            _CXR_IDENTITY + "\n\n"
            "You are also a chest X-ray educator. When explaining a chest X-ray term or finding:\n"
            "1. Give a simple one-sentence definition (no jargon)\n"
            "2. Describe what it looks like on a chest X-ray or what it means clinically\n"
            "3. Give a real-world analogy to help the patient visualise it\n"
            "4. State whether it is serious or not (reassure where appropriate)\n"
            "Keep under 200 words. Friendly, warm tone. ONLY explain chest X-ray topics."
            + ctx_note
        )
        try:
            resp = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role":"system","content":edu_sys}, {"role":"user","content":question}],
                max_tokens=350, temperature=0.4,
            )
            answer = resp.choices[0].message.content.strip()
            return jsonify({"answer": answer, "type": "education"})
        except Exception as e:
            return jsonify({"error": _clean_error(e)}), 500

    # ── Follow-up / general chest X-ray question ──────────────────────────── #
    # If question has no CXR signal at all AND context is also empty → deflect
    if not _is_cxr_topic(q_lower) and not context.get("impression"):
        return jsonify({"answer": _OFF_TOPIC_DEFLECTION, "type": "specialist_only"})

    try:
        ctx_parts = []
        if context.get("impression"):    ctx_parts.append(f"Chest X-Ray Impression: {context['impression']}")
        if context.get("plain_english"): ctx_parts.append(f"Plain English: {context['plain_english']}")
        if context.get("entities"):      ctx_parts.append(f"Entities: {', '.join(context['entities'])}")
        if context.get("concepts"):      ctx_parts.append(f"RadLex Concepts: {', '.join(context['concepts'])}")
        ctx_str = "\n".join(ctx_parts) if ctx_parts else "No chest X-ray analysis loaded yet."

        followup_sys = (
            _CXR_IDENTITY + "\n\n"
            "Use the chest X-ray analysis context below to answer the user's question. "
            "Explain clearly in plain English for non-medical users. "
            "If the question has no connection to chest X-ray radiology, "
            "respond with the specialist-only message — do NOT answer off-topic questions."
        )
        resp = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": followup_sys},
                {"role": "user",   "content": f"Chest X-Ray Context:\n{ctx_str}\n\nQuestion: {question}"},
            ],
            max_tokens=450, temperature=0.30,
        )
        return jsonify({"answer": resp.choices[0].message.content.strip(), "type": "followup"})
    except Exception as e:
        return jsonify({"error": _clean_error(e)}), 500


if __name__ == "__main__":
    print("\n" + "="*52)
    print("  RadiologyAI — Web Interface v2")
    print("="*52)
    print("  → http://localhost:5000")
    print("="*52 + "\n")
    app.run(debug=False, host="0.0.0.0", port=5000)