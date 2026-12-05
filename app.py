import glob
import os

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="국내 식품 회수·판매중지 위해 요인 분석 대시보드",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------- 0. Matplotlib/Seaborn 한글 폰트 설정 (packages.txt: fonts-nanum) ----------
def configure_korean_font():
    nanum_files = glob.glob("/usr/share/fonts/truetype/nanum/*.ttf")
    if nanum_files:
        for path in nanum_files:
            fm.fontManager.addfont(path)
        preferred = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
        target = preferred if os.path.exists(preferred) else nanum_files[0]
        plt.rcParams["font.family"] = fm.FontProperties(fname=target).get_name()
        plt.rcParams["axes.unicode_minus"] = False
        return

    installed = {f.name for f in fm.fontManager.ttflist}
    for font_name in ["NanumGothic", "Malgun Gothic", "AppleGothic"]:
        if font_name in installed:
            plt.rcParams["font.family"] = font_name
            plt.rcParams["axes.unicode_minus"] = False
            return
    plt.rcParams["axes.unicode_minus"] = False


configure_korean_font()

# ---------- 1. 상수 및 전처리 ----------
REASON_ORDER = [
    "화학적 위해·부정물질",
    "미생물·식중독균",
    "무등록·불법원료",
    "이물 혼입",
    "잔류농약·의약품",
    "품질·함량 부적합",
    "표시·기한 위반",
    "기타",
]

MPL_REASON_COLORS = {
    "무등록·불법원료": "#1F77B4",
    "미생물·식중독균": "#FF7F0E",
    "이물 혼입": "#D62728",
    "잔류농약·의약품": "#8C564B",
    "표시·기한 위반": "#E377C2",
    "품질·함량 부적합": "#BCBD22",
    "화학적 위해·부정물질": "#17BECF",
    "기타": "#7F7F7F",
}

GRADE_ORDER = ["1등급", "2등급", "3등급", "자율회수", "등급미상"]


def classify_reason(text: str) -> str:
    t = str(text)
    if any(k in t for k in ["세균", "대장균", "리스테리아", "황색포도상구균", "살모넬라", "바실러스", "클로스트리디움", "곰팡이", "진균", "노로바이러스", "비브리오", "미생물", "식중독"]):
        return "미생물·식중독균"
    if any(k in t for k in ["잔류농약", "농약", "동물용의약품", "항생제", "항균"]):
        return "잔류농약·의약품"
    if any(k in t for k in ["이물", "유리", "금속", "플라스틱", "벌레", "쇳가루", "돌", "비닐"]):
        return "이물 혼입"
    if any(k in t for k in ["중금속", "납", "카드뮴", "수은", "비
