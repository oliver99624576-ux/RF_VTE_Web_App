"""Streamlit 术前风险研究工具。页面不接收模型上传，不记录输入。"""
from pathlib import Path
import math, hashlib, io
import joblib
import pandas as pd
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

FEATURES = ["SMD", "SMI", "age", "dimer", "albumin", "FIB", "CYFRA211"]
MODEL_HASH = "bcccd61e3a96adc1c158bb8ddb323cd60189fe79b82578a99180c8cef6ce2d52"
RF_THRESHOLD = 0.24252458545768224


def risk_group(p):
    # 与原训练脚本 classification_metrics 一致，按未舍入的概率判定。
    if p is None:
        return ""
    return "高风险" if p >= RF_THRESHOLD else "低风险"



st.set_page_config(page_title="肺癌术后 VTE 风险计算器", layout="wide", initial_sidebar_state="collapsed")
st.html("""<style>
.stApp {background:#f0f5f8; color:#123649}
.stMainBlockContainer {max-width:1216px; padding:3.2rem 3.4rem 1.5rem}
header[data-testid=stHeader]{background:transparent;height:2.6rem}
.stApp,.stApp p,.stApp button,.stApp input {font-family:Inter,"Segoe UI","Microsoft YaHei","PingFang SC",system-ui,sans-serif}
.st-key-enter,.st-key-report,.st-key-notes {background:#fff;border:1px solid #dbe6eb!important;border-radius:18px!important;box-shadow:0 4px 14px #12394c05}
.st-key-enter,.st-key-report{padding:24px 26px!important}
.st-key-notes{padding:0 22px!important}
.st-key-enter [data-testid=stTextInput] input {color:#14394e!important;-webkit-text-fill-color:#14394e!important;font-size:17px;font-weight:550;min-height:43px;font-variant-numeric:tabular-nums;padding:0 13px}
.st-key-enter [data-testid=stTextInput] input::placeholder{font-weight:400;font-size:15px;-webkit-text-fill-color:#8294a0!important}
.st-key-enter [data-baseweb=input],.st-key-enter [data-baseweb=base-input]{background:#f8fafc!important;border-radius:9px}
.st-key-enter [data-baseweb=input]{border:1px solid #ccdae2!important}
.st-key-enter [data-baseweb=input]:focus-within{box-shadow:0 0 0 3px #d1f1ec;border-color:#148780!important}
.st-key-enter [data-testid=stTextInput] label{margin-bottom:6px}
.st-key-enter [data-testid=stTextInput] label p {font-size:14px;color:#2d4c61!important;font-weight:550!important}
.st-key-enter [data-testid=stCheckbox] label p{font-size:14px!important;color:#425e70!important}
.st-key-enter [data-testid=stCheckbox] label:has(input:checked)>span:first-child{background:#00786e!important}
.st-key-enter button[kind] {border:1px solid #ccdae2;border-radius:10px;min-height:46px;background:white;color:#264c60}
.st-key-enter button[kind]:hover{border-color:#008b7d;color:#00756c;background:#effbf9}
.st-key-enter button p{font-size:15px;font-weight:550}
.st-key-assess button[kind]{background:#007d74!important;color:#fff!important;border-color:#007d74!important}
.st-key-assess button[kind]:hover{background:#00675f!important}
.st-key-enter button[kind]:focus-visible{outline:3px solid #86c7e0!important}
.st-key-notes details,.st-key-notes details summary{background:#fff!important;color:#14394e!important;border:0!important}
.st-key-notes details p,.st-key-notes details li {color:#405c6e!important;font-size:15px;line-height:1.8}
.st-key-notes details summary p {font-size:16px!important;color:#12394d!important;font-weight:650!important}
.st-key-notes details summary {padding:15px 0!important}
.st-key-notes details summary:hover{color:#00786e!important}
.mast{position:relative;overflow:hidden;border-radius:19px;color:white;background:radial-gradient(ellipse at 89% 85%,#116663 0,transparent 52%),linear-gradient(105deg,#0d3044,#124b59);padding:25px 33px}
.mast .art{height:100%;width:auto;position:absolute;right:1.5%;top:0;pointer-events:none}
.over {position:relative;z-index:1;color:#94eadb;display:flex;align-items:center;gap:10px;font-size:14px;font-weight:600;letter-spacing:.8px}
.mast h1{position:relative;z-index:1;font:700 clamp(25px,2.6vw,33px)/1.4 "Microsoft YaHei","PingFang SC",system-ui,sans-serif;color:white;margin:6px 0!important;padding:0!important;letter-spacing:.4px}
.mast .small{position:relative;z-index:1;color:#d5e6ee;font-size:15px;line-height:1.65}
.sec{display:flex;align-items:center;gap:10px;font-weight:680;font-size:18px;color:#12394c;line-height:1.55}
.ic{width:32px;height:32px;display:grid;place-items:center;background:#e4f5f2;color:#027e72;border-radius:9px}
.lab{border-top:1px solid #e2eaf0;padding-top:17px;margin-top:1px}
.status{font-size:13px;font-weight:550;color:#136c69;background:#e5f6f3;border-radius:20px;padding:3px 10px;margin-left:auto}
.meter{text-align:center;width:100%;position:relative;max-width:300px;margin:6px auto 0}
.meter .dial{display:block;width:100%;height:auto}
.meter .value{position:absolute;top:43%;width:100%;color:#0b3748;font-size:clamp(32px,3.45vw,46px);font-weight:700;line-height:1.25;letter-spacing:-1px;font-variant-numeric:tabular-nums}
.meter .label{position:absolute;top:74%;font-size:14px;color:#4f697a;width:100%}
.meter .ends{display:flex;justify-content:space-between;margin:0 5px;font-size:13px;color:#607988}
.boxnote {display:flex;gap:10px;padding:13px 15px;font-size:14px;line-height:1.75;border-radius:10px;background:#ecf8f6;color:#155e5a}
.boxnote img{flex:none;margin-top:2px}
.warn{background:#fff4e5;color:#844507}
.modeltitle{color:#24455b;font-weight:650;font-size:16px;margin:2px 0 6px}
.lineitem{display:flex;align-items:center;justify-content:space-between;gap:10px;color:#526f81;border-bottom:1px solid #e4ecf1;font-size:14px;padding:10px 0}
.lineitem:last-child {border-bottom:none;padding-bottom:0}
.lineitem b{color:#1c4055;font-weight:550;text-align:right}
.foot{display:flex;gap:8px;align-items:flex-start;color:#4b6679;font-size:14px;line-height:1.65;padding:0 4px 10px}
.foot img{flex:none;margin-top:2px}
@media(max-width:1100px){.stMainBlockContainer{padding:3.1rem 1.3rem 1rem}.mast .art{right:-3%}.st-key-enter,.st-key-report{padding:19px!important}.mast .small{max-width:70%}}
@media(max-width:830px){.mast .art{opacity:.33}.mast .small{max-width:100%}.meter .value{font-size:33px}.sec{font-size:17px}}
@media(max-width:640px){.mast{padding:19px}.mast h1{font-size:24px}.mast .art{opacity:.18;right:-26%}.stMainBlockContainer{padding:2.9rem .85rem 1rem}.st-key-enter,.st-key-report{padding:18px!important}.meter .value{font-size:38px}.mast .small{font-size:14px}.st-key-notes{padding:0 12px!important}}
.glyph{width:20px;height:20px;max-width:none!important}.over .glyph{filter:brightness(0) invert(1)}
.st-key-enter [data-testid=stCheckbox] label:has(input:checked)>span:first-child{border-color:#00786e!important}
.mast .art{max-width:none}
.meter .dial{max-height:155px}
.st-key-report .meter{max-width:258px}
.meter .value{font-size:clamp(32px,3.3vw,42px);top:39%}.meter .label{top:71%}
.lineitem{padding:8px 0}.boxnote{padding:11px 13px}
@media(max-width:380px){.meter .value{font-size:29px}}
.st-key-enter [data-testid=stCheckbox] label:has(input:checked)>span:first-child{position:relative;background-image:none!important}
.st-key-enter [data-testid=stCheckbox] label:has(input:checked)>span:first-child::after{content:"";position:absolute;left:4px;top:1px;width:5px;height:9px;transform:rotate(45deg);border:solid white;border-width:0 2px 2px 0}
.status.low{background:#e0f5e9;color:#14643d}.status.high{background:#fee7e7;color:#ac2836}
.status.high,.status.low{font-size:14px;font-weight:700;white-space:nowrap}
.meter.low .value{color:#116940}.meter.high .value{color:#b32e42}
.cutline {display:flex;align-items:center;justify-content:center;gap:7px;font-size:14px;color:#40566e;margin-top:-7px}
.cutline i{width:3px;height:13px;border-radius:2px;display:inline-block;background:#233f57}
.boxnote.high{background:#fff0ef;color:#942236}.boxnote.low{background:#edf9f2;color:#165f40}
.st-key-report {gap:13px!important}
@media(max-width:390px){.sec{gap:6px;font-size:16px}.status{padding:3px 7px}.status.high,.status.low{font-size:13px}}
</style>""")

@st.cache_resource(show_spinner=False)
def load_model(digest):
    # 仅加载部署包内经过校验的模型，不接受网页上传的 pickle 文件。
    data = Path(__file__).with_name("best_model_RF.pkl").read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("模型校验失败")
    rf = joblib.load(io.BytesIO(data))
    if (not isinstance(rf, CalibratedClassifierCV)
            or list(rf.feature_names_in_) != FEATURES
            or list(rf.classes_) != [0, 1]
            or rf.method != "sigmoid"
            or len(rf.calibrated_classifiers_) != 1
            or not isinstance(rf.calibrated_classifiers_[0].estimator.named_steps["clf"],
                              RandomForestClassifier)):
        raise ValueError("模型类型或七项变量不匹配")
    return rf


def probability(model, row):
    # 原始单位输入，完整管道已包含 StandardScaler 和 sigmoid 概率校准。
    frame = pd.DataFrame([row], columns=FEATURES, dtype=float)
    pos = list(model.classes_).index(1)
    p = float(model.predict_proba(frame)[0, pos])
    if not (0.0 <= p <= 1.0):
        raise ValueError("概率无效")
    return p


try:
    model = load_model(MODEL_HASH)
except FileNotFoundError:
    st.error("未找到 best_model_RF.pkl，请检查模型是否与 app.py 在同一目录。")
    st.stop()
except Exception as exc:
    st.error("模型加载失败，请检查是否上传了同一批生成的文件，核实 Python 及依赖版本。")
    st.caption(type(exc).__name__)
    st.stop()

import base64
import re


def show(markup):
    # Streamlit 的 HTML 过滤器可能移除内联矢量元素，使用独立的 SVG 图片。
    def image_tag(match):
        svg = match.group(0).replace('currentColor','#0c8178')
        cls = "art" if 'class="art"' in svg else "dial" if 'viewBox="0 0 300' in svg else "glyph"
        svg = svg.replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ',1)
        encoded = base64.b64encode(svg.encode()).decode()
        return f'<img alt="" class="{cls}" src="data:image/svg+xml;base64,{encoded}">'
    st.html(re.sub(r"<svg\b.*?</svg>", image_tag, markup, flags=re.DOTALL))


# 插画和仪表均为矢量图，无需外部图片或 CDN。
def icon(name):
    paths = {
        "ct": '<path d="M8 3H4a1 1 0 0 0-1 1v4m13-5h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m13-5v4a1 1 0 0 1-1 1h-4"/><circle cx="12" cy="12" r="5"/><path d="M9 12h6m-3-3v6"/>',
        "lab": '<path d="M8 3h8M10 3v6l-6 9a2 2 0 0 0 2 3h12a2 2 0 0 0 2-3l-6-9V3M7 14h10"/><circle cx="12" cy="17.5" r=".6"/>',
        "risk": '<path d="M3 18a10 10 0 1 1 18 0M12 14l5-6M5 12h1M9 7l1 1M18 12h1"/><circle cx="12" cy="14" r="1.5"/>',
        "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.3"/>',
        "privacy": '<path d="M12 3L4 6v6q0 5 8 10 8-5 8-10V6zM8 12l3 3 5-6"/>',
        "pulse": '<path d="M1 12h5l3-8 5 16 3-8h6"/>'
    }
    return f'<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{paths[name]}</svg>'


def heading(kind, title, flag=""):
    tone = {"高风险":"high", "低风险":"low"}.get(flag, "")
    badge = f'<span class="status {tone}">{flag}</span>' if flag else ""
    return f'<div class="sec {kind}"><span class="ic">{icon(kind)}</span>{title}{badge}</div>'


def chest_art():
    # 页眉装饰图案，不用于定位或测量。
    shape = "M171 37 C156 13 128 33 108 64 Q83 102 89 134 Q94 149 119 138 L154 128 Q177 124 176 100 L173 78 Q168 65 171 37Z"
    half = f'<path d="{shape}" fill="#9df4e2" fill-opacity=".10" stroke="#8cd9cf" stroke-width="1.4"/>'
    half += '<path d="M187 50Q175 64 158 73T129 102M157 74Q146 63 145 47M150 79L147 108M144 85L120 80M170 65L163 48" fill="none" stroke="#a4e9dc" stroke-width="2.5"/>'
    half += '<path d="M151 65L137 62 129 53M145 53l8-10M137 62l-13 4M145 85l-12-15M124 81l-11 9M139 91l-24 5-9 13M129 101l-9 13-14 5M129 102l2 12-9 12M148 96l12 11 1 10M147 108l-7 10M158 74l4 18 7 8M162 91l-6 6" stroke="#8fd3cb" stroke-width="1.5" fill="none"/>'
    marks = ''.join(f'<circle cx="{x}" cy="{y}" r="1.05" fill="#a1eee7" opacity=".29"/>' for x in range(15,370,15) for y in range(12,153,15) if not 70<x<310)
    return f"""<svg class="art" aria-hidden="true" viewBox="0 0 376 160" fill="none" stroke-linecap="round" stroke-linejoin="round">
    {marks}<g stroke="#91eee1" opacity=".15"><circle cx="188" cy="80" r="112"/><circle cx="188" cy="80" r="132"/></g>
    <g transform="translate(0 3)">{half}<g transform="translate(376 0) scale(-1 1)">{half}</g>
    <path d="M188 11V49M188 48L173 63M188 48L203 63" stroke="#9fe7da" stroke-width="6"/>
    <path d="M185 18h6m-6 7h6m-6 7h6m-6 7h6" stroke="#296561" stroke-width="1.5"/></g></svg>"""


def gauge(p):
    shown = "—" if p is None else f"{p:.2%}"
    frac = p if p is not None else 0.0
    theta = math.pi * (1 + frac)
    x, y = 150 + 132 * math.cos(theta), 148 + 132 * math.sin(theta)
    arc = "M18 148 A132 132 0 0 1 282 148"
    ticks = []
    for n in range(21):
        t = math.pi * (1+n/20)
        inner=108 if n%5==0 else 113
        ticks.append(f'<path d="M{150+inner*math.cos(t)} {148+inner*math.sin(t)}L{150+118*math.cos(t)} {148+118*math.sin(t)}" stroke="#acc4cb" stroke-width="1.4"/>')
    tone = {"高风险":"high", "低风险":"low"}.get(risk_group(p), "")
    color = "#be3549" if tone == "high" else "#168052"
    angle = math.pi * (1 + RF_THRESHOLD)
    u, v = math.cos(angle), math.sin(angle)
    tick = f'<path d="M{150+120*u} {148+120*v} L{150+144*u} {148+144*v}" stroke="#fff" stroke-width="6"/><path d="M{150+120*u} {148+120*v} L{150+144*u} {148+144*v}" stroke="#233f57" stroke-width="3"/>'
    marker = "" if p is None else f'<path d="{arc}" pathLength="100" stroke="{color}" stroke-width="14" stroke-dasharray="{frac*100} 100"/><circle r="7.5" cx="{x}" cy="{y}" fill="{color}" stroke="#fff" stroke-width="3"/>'
    return f"""<div class="meter {tone}"><svg viewBox="0 0 300 161" aria-hidden="true" fill="none" stroke-linecap="round">
    <path d="{arc}" stroke="#e0ebef" stroke-width="14"/>{marker}{tick}{''.join(ticks)}</svg>
    <div class="value">{shown}</div><div class="label">30 天预测概率</div><div class="ends"><span>0%</span><span>100%</span></div></div><div class="cutline"><i></i>模型分类阈值 {RF_THRESHOLD:.2%}</div>"""


show(f"""<div class="mast">{chest_art()}
<div class="over">{icon('pulse')}胸外科　/　术前风险评估</div>
<h1>非小细胞肺癌术后 VTE 风险计算器</h1>
<div class="small">利用术前胸部 CT 与实验室指标，估计术后 30 天内发生静脉血栓栓塞症的概率。</div></div>""")

labels = {
    "age":"年龄（岁）", "SMI":"SMI（cm²/m²）", "SMD":"SMD（HU）",
    "FIB":"纤维蛋白原 FIB（g/L）", "albumin":"白蛋白 ALB（g/L）",
    "CYFRA211":"CYFRA21-1（ng/mL）", "dimer":"D-二聚体（mg/L）"
}
example = {"age":"60", "SMI":"13.5", "SMD":"40", "FIB":"3.2", "albumin":"42", "CYFRA211":"2.5", "dimer":"0.4"}


def invalidate():
    st.session_state.pop("assessed", None)


def changed():
    invalidate()
    st.session_state["units"] = False


def set_fields(use_example):
    for k in FEATURES:
        st.session_state[k] = example[k] if use_example else ""
    st.session_state["units"] = use_example
    invalidate()


def validate(k, x):
    if not math.isfinite(x):
        return False
    if k == "age":
        return 18 <= x <= 120 and x.is_integer()
    if k == "SMD":
        return -29 <= x <= 150
    return 0 <= x < 1e6 if k in ("dimer", "CYFRA211") else 0 < x < 1e6


def input_row(keys):
    for col, key in zip(st.columns(len(keys)),keys):
        vals[key] = col.text_input(labels[key], key=key, placeholder="请输入数值",
                                   on_change=changed, max_chars=18)


left, right = st.columns([1.65,1], gap="medium")
vals = {}
with left:
    with st.container(border=True, key="enter"):
        show(heading("ct","年龄与 T12 骨骼肌参数"))
        show('<div style="color:#526f81;font-size:14px;line-height:23px">请填写术前原始测量值，无需自行标准化。SMI 和 SMD 均取自 T12 下终板层面。</div>')
        input_row(["age","SMI","SMD"])
        show(heading("lab","术前实验室指标"))
        input_row(["FIB","albumin"])
        input_row(["CYFRA211","dimer"])
        confirmed = st.checkbox("已核对单位与 D-二聚体报告口径（FEU 或 DDU），或仅使用虚构示例",
                                key="units", on_change=invalidate)
        c, e, d = st.columns([1.5,1.15,.92])
        run = c.button("计算预测概率", type="primary", key="assess", use_container_width=True)
        e.button("填入虚构示例", key="demo", on_click=set_fields, args=(True,), use_container_width=True)
        d.button("清空输入", key="clear", on_click=set_fields, args=(False,), use_container_width=True)

fingerprint = (tuple(vals.items()), confirmed, MODEL_HASH)
if run:
    st.session_state["assessed"] = fingerprint

p = None
notice = "输入全部 7 项术前指标并核对单位后，点击计算。也可先填入虚构示例试算。"
flag = "待计算"
warn = ""
if st.session_state.get("assessed") == fingerprint:
    row, bad = {}, []
    for k,v in vals.items():
        try:
            x = float(v.strip())
            if not validate(k,x):
                raise ValueError
            row[k] = x
        except (ValueError,OverflowError):
            bad.append(labels[k])
    if bad:
        notice = "请检查缺失或无效的输入：" + "、".join(bad)
    elif not confirmed:
        notice = "请确认各指标单位及 D-二聚体报告口径与建模数据一致。"
    else:
        try:
            p = probability(model,row)
        except (ValueError,OverflowError,RuntimeError):
            notice = "计算未完成，请检查输入数值与模型文件。"
    if p is None:
        warn, flag = "warn", "请核对"
    else:
        is_example = all(row[k] == float(example[k]) for k in FEATURES)
        flag = risk_group(p)
        warn = "high" if flag == "高风险" else "low"
        prefix = "虚构示例 · " if is_example else ""
        if f"{p:.2%}" == f"{RF_THRESHOLD:.2%}":
            detail = "显示值接近阈值，分组按未四舍五入的概率计算。"
        else:
            detail = "预测概率高于分类阈值。" if p > RF_THRESHOLD else "预测概率低于分类阈值。"
        notice = prefix + detail + "分层仅供研究，不作为抗凝指征。"
elif vals == example:
    flag,notice = "虚构示例","已填入虚构数据，点击“计算预测概率”查看示例结果。"

with right:
    with st.container(border=True, key="report"):
        show(heading("risk","术后 VTE 风险",flag))
        show(gauge(p))
        show(f'<div class="boxnote {warn}">{icon("info")}<span>{notice}</span></div>')
        show("""<div class="modeltitle">模型信息</div>
        <div class="lineitem">研究人群<b>成人 NSCLC 手术患者</b></div>
        <div class="lineitem">预测结局<b>新发 DVT 和 / 或 PE</b></div>
        <div class="lineitem">预测模型<b>随机森林（RF）</b></div>
        <div class="lineitem">概率校准<b>Sigmoid 校准</b></div>""")

with st.container(border=True, key="notes"):
    with st.expander("指标测量与单位说明", expanded=False):
        st.markdown("""
- **年龄**　以接受手术时的周岁为准。页面仅接受 18～120 的整数。
- **骨骼肌指数（SMI）**　在术前胸部平扫 CT 的 T12 椎体下终板层面勾画双侧竖脊肌，用总横截面积（cm²）除以身高（m）的平方。请勿直接输入肌肉面积或 L3 层面的指数。
- **骨骼肌密度（SMD）**　取上述双侧竖脊肌分割区域的平均 CT 衰减值，单位为 HU。原研究分割阈值为 −29～150 HU。
- **术前实验室检查**　使用术前最近一次测量值。纤维蛋白原（FIB）和血清白蛋白（ALB）以 g/L 计，细胞角蛋白 19 片段（CYFRA21-1）以 ng/mL 计，D-二聚体以 mg/L 计。
- **单位核对**　请核对纤维蛋白原等效单位（FEU）或 D-二聚体单位（DDU）是否与建模时一致。网页不进行单位换算。所有指标均使用原始数值，标准化由模型完成。
""")
    with st.expander("模型适用范围与结果解读", expanded=False):
        st.markdown("""
本工具基于单中心回顾性队列开发，研究对象为接受根治性肺切除术且术后病理证实为非小细胞肺癌（NSCLC）的成人。预测结局为术后 30 天内经影像学证实的新发深静脉血栓形成（DVT）和/或肺栓塞（PE）。

**分层方法**　基于训练集 5 折交叉验证的汇总折外预测（OOF），选取 Youden 指数最大时对应的概率作为分类阈值。校准 RF 模型阈值为 0.24252458545768224（约 24.25%）。概率达到或超过阈值归入模型高风险组，低于阈值归入模型低风险组。分组按未舍入值计算，显示百分数保留两位小数。

**内部评价**　共 927 例，训练集 648 例（VTE 122 例），验证集 279 例（VTE 53 例）。分层不能确认或排除 VTE。

页面显示经校准的模型概率。模型仅经内部验证，尚需外部验证。模型分类阈值不能直接用作临床干预阈值。更改任何指标后请重新核对单位并计算。输入格式检查不能代替原始数据核查。
""")
        st.caption(f"模型文件校验码（SHA-256 前 12 位）　{MODEL_HASH[:12]}")
show(f'<div class="foot">{icon("privacy")}仅供科研演示。网页输入会发送到运行应用的服务器，请使用虚构数据，不要填写患者身份信息或据此作出诊疗决策。</div>')
