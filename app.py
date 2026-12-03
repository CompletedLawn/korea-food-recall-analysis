import glob
import os
import re
from collections import Counter

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="국내 식품 회수·판매중지 다차원 분석 대시보드",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------- 0. Matplotlib/Seaborn 한글 폰트 설정 (packages.txt: fonts-nanum 대응) ----------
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
GRADE_COLORS = {
    "1등급": "#D94848",
    "2등급": "#F28E2B",
    "3등급": "#4E79A7",
    "자율회수": "#59A14F",
    "등급미상": "#A0A0A0",
}


def classify_reason(text: str) -> str:
    t = str(text)
    if any(k in t for k in ["세균", "대장균", "리스테리아", "황색포도상구균", "살모넬라", "바실러스", "클로스트리디움", "곰팡이", "진균", "노로바이러스", "비브리오", "미생물", "식중독"]):
        return "미생물·식중독균"
    if any(k in t for k in ["잔류농약", "농약", "동물용의약품", "항생제", "항균"]):
        return "잔류농약·의약품"
    if any(k in t for k in ["이물", "유리", "금속", "플라스틱", "벌레", "쇳가루", "돌", "비닐"]):
        return "이물 혼입"
    if any(k in t for k in ["중금속", "납", "카드뮴", "수은", "비소", "아플라톡신", "제랄레논", "벤조피렌", "MCPD", "프탈레이트", "DEHP", "용출", "포름알데히드", "초산에틸", "타르색소", "보존료", "첨가물", "알레르기", "알러지", "아황산", "발색제", "파라핀", "소르빈산", "안식향산", "메탄올", "에틸카바메이트", "독소", "히스타민", "잔류용매", "벤젠", "산화방지제", "감미료", "색소", "형광증백제", "타다라필", "실데나필", "피록시캄", "발기부전", "기준초과", "기준 초과", "기준치 초과", "불검출", "양성"]):
        return "화학적 위해·부정물질"
    if any(k in t for k in ["무등록", "무신고", "영업등록", "영업신고", "미신고", "미등록", "수입신고", "품목제조보고", "허용되지 않는", "사용불가", "사용금지", "원료"]):
        return "무등록·불법원료"
    if any(k in t for k in ["표시", "유통기한", "소비기한", "제조일자", "경과", "변조", "허위", "과대광고"]):
        return "표시·기한 위반"
    if any(k in t for k in ["함량", "붕해", "산가", "과산화물가", "성상", "수분", "회분", "당도", "알코올", "프로바이오틱스", "진세노사이드", "기능성", "영양", "품질", "부적합"]):
        return "품질·함량 부적합"
    return "기타"


def normalize_region(addr) -> str:
    if pd.isna(addr):
        return "미상"
    s = str(addr).strip()
    mapping = [
        ("경기", "경기"),
        ("서울", "서울"),
        ("인천", "인천"),
        ("부산", "부산"),
        ("대구", "대구"),
        ("대전", "대전"),
        ("울산", "울산"),
        ("세종", "세종"),
        ("강원", "강원"),
        ("충청북", "충북"), ("충북", "충북"),
        ("충청남", "충남"), ("충남", "충남"),
        ("전북", "전북"), ("전라북", "전북"),
        ("전남광주", "전남·광주"), ("전남", "전남·광주"), ("광주", "전남·광주"),
        ("경상북", "경북"), ("경북", "경북"),
        ("경상남", "경남"), ("경남", "경남"),
        ("제주", "제주"),
    ]
    for prefix, label in mapping:
        if s.startswith(prefix):
            return label
    return "기타"


@st.cache_data
def load_data() -> pd.DataFrame:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "I0490.csv")
    df = pd.read_csv(csv_path, encoding="utf-8")
    df["CRET_DT"] = pd.to_datetime(df["CRET_DTM"], errors="coerce")
    df["YEAR"] = df["CRET_DT"].dt.year
    df["MONTH"] = df["CRET_DT"].dt.month
    df["PERIOD_GROUP"] = df["YEAR"].apply(
        lambda y: "최근 2년 (2025~2026)" if y >= 2025 else "과거 기간 (2013~2024)"
    )
    df["PRDLST_TYPE_CLEAN"] = df["PRDLST_TYPE"].fillna("미분류(무등록 등)")
    df["GRADE_CLEAN"] = df["RTRVL_GRDCD_NM"].fillna("등급미상")
    df["REASON_CAT"] = df["RTRVLPRVNS"].apply(classify_reason)
    df["REGION"] = df["ADDR"].apply(normalize_region)
    df["LCNS_STATUS"] = df["LCNS_NO"].notnull().map({True: "인허가번호 보유", False: "인허가번호 미보유"})
    df["REPORT_STATUS"] = df["PRDLST_REPORT_NO"].notnull().map({True: "품목보고번호 보유", False: "품목보고번호 미보유"})
    df["FIRST_IMG"] = df["IMG_FILE_PATH"].apply(
        lambda x: str(x).split(",")[0].strip() if pd.notna(x) and str(x).strip() else ""
    )
    return df


df_raw = load_data()

# ---------- 2. 사이드바 전역 필터 ----------
st.sidebar.title("🎛️ 분석 필터")
st.sidebar.caption("출처: 식약처 식품안전나라 Open API (`I0490.csv`, 총 389건)")

min_year = int(df_raw["YEAR"].min())
max_year = int(df_raw["YEAR"].max())

period_mode = st.sidebar.radio(
    "기간 빠른 선택",
    ["전체 기간 (2013~2026)", "최근 2년 집중 구간 (2025~2026)", "과거 기간 (2013~2024)", "직접 선택"],
    index=0,
)

if period_mode == "전체 기간 (2013~2026)":
    year_range = (min_year, max_year)
elif period_mode == "최근 2년 집중 구간 (2025~2026)":
    year_range = (2025, max_year)
elif period_mode == "과거 기간 (2013~2024)":
    year_range = (min_year, 2024)
else:
    year_range = st.sidebar.slider("공고 등록 연도 범위", min_year, max_year, (min_year, max_year))

available_grades = [g for g in GRADE_ORDER if g in df_raw["GRADE_CLEAN"].unique()]
selected_grades = st.sidebar.multiselect("회수 등급", available_grades, default=available_grades)

available_types = df_raw["PRDLST_TYPE_CLEAN"].value_counts().index.tolist()
selected_types = st.sidebar.multiselect("식품 유형", available_types, default=available_types)

available_reasons = [r for r in REASON_ORDER if r in df_raw["REASON_CAT"].unique()]
selected_reasons = st.sidebar.multiselect("위해 사유 범주", available_reasons, default=available_reasons)

df_all_years = df_raw[
    df_raw["GRADE_CLEAN"].isin(selected_grades)
    & df_raw["PRDLST_TYPE_CLEAN"].isin(selected_types)
    & df_raw["REASON_CAT"].isin(selected_reasons)
].copy()

df = df_all_years[df_all_years["YEAR"].between(year_range[0], year_range[1])].copy()

# ---------- 3. 헤더 및 상단 KPI ----------
st.title("🔍 뉴스 속 위생 불량, 정말 가장 위험한 식품 사고일까?")
st.markdown(
    "식약처 식품 회수·판매중지 공공데이터(`I0490.csv`)를 **Matplotlib · Seaborn 정밀 분석 차트**와 **Plotly 인터랙티브 다차원 시각화**로 함께 탐색하는 대시보드입니다."
)

if df.empty:
    st.warning("현재 필터 조건에 해당하는 데이터가 없습니다. 좌측 사이드바에서 필터를 조정해 주세요.")
    st.stop()

total_n = len(df)
g1_n = int((df["GRADE_CLEAN"] == "1등급").sum())
g1_pct = g1_n / total_n * 100
hygiene_n = int(df["REASON_CAT"].isin(["미생물·식중독균", "이물 혼입"]).sum())
hygiene_pct = hygiene_n / total_n * 100
top_reason = df["REASON_CAT"].value_counts().index[0]
top_reason_cnt = int(df["REASON_CAT"].value_counts().iloc[0])

k1, k2, k3, k4 = st.columns(4)
k1.metric("선택 조건 회수 건수", f"{total_n:,}건", f"전체 389건 중 {total_n / len(df_raw) * 100:.1f}%")
k2.metric("1등급 (최고위해) 건수", f"{g1_n:,}건", f"비중 {g1_pct:.1f}%", delta_color="inverse")
k3.metric("미생물 + 이물 합계", f"{hygiene_n:,}건", f"비중 {hygiene_pct:.1f}%")
k4.metric("최다 위해 사유", top_reason, f"{top_reason_cnt}건 ({top_reason_cnt / total_n * 100:.1f}%)")

st.divider()

# ---------- 4. 5개 탭 ----------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 1. 핵심 구조 & 통념 검증",
    "⚠️ 2. 데이터 특징·한계 & 반전",
    "⏳ 3. 인허가 이중 검증 & 계절성",
    "🗺️ 4. 세부 품목 · 지역 · 반복 업체",
    "🔎 5. 원문 키워드 & 제품 검색기",
])

# ==================== TAB 1: 기존 Matplotlib/Seaborn 3종 + Plotly 생키 ====================
with tab1:
    st.subheader("① 식품 유형별 위해 요인 구조 — 유형 내 비중 % 히트맵 (Seaborn)")
    top_types_hm = df["PRDLST_TYPE_CLEAN"].value_counts().head(7).index.tolist()
    df_hm = df[df["PRDLST_TYPE_CLEAN"].isin(top_types_hm)]

    if not df_hm.empty:
        ct_cnt = pd.crosstab(df_hm["PRDLST_TYPE_CLEAN"], df_hm["REASON_CAT"])
        col_order_hm = [
            c for c in [
                "기타", "무등록·불법원료", "미생물·식중독균", "이물 혼입",
                "잔류농약·의약품", "표시·기한 위반", "품질·함량 부적합", "화학적 위해·부정물질",
            ]
            if c in ct_cnt.columns
        ]
        ct_cnt = ct_cnt.reindex(index=top_types_hm, columns=col_order_hm, fill_value=0)
        ct_pct = ct_cnt.div(ct_cnt.sum(axis=1), axis=0) * 100

        annot_df = pd.DataFrame(
            [
                [f"{ct_pct.iloc[i, j]:.0f}%\n({ct_cnt.iloc[i, j]})" if ct_cnt.iloc[i, j] > 0 else "" for j in range(ct_cnt.shape[1])]
                for i in range(ct_cnt.shape[0])
            ],
            index=ct_pct.index,
            columns=ct_pct.columns,
        )

        fig_hm, ax_hm = plt.subplots(figsize=(11, 5.2))
        sns.heatmap(
            ct_pct,
            annot=annot_df,
            fmt="",
            cmap="YlOrRd",
            linewidths=0.6,
            linecolor="white",
            cbar_kws={"label": "유형 내 비중 (%)"},
            annot_kws={"size": 9.5},
            ax=ax_hm,
        )
        ax_hm.set_title("식품 유형별 위해 요인 구조 (유형 내 비중 %)", fontsize=13, fontweight="bold", pad=12)
        ax_hm.set_xlabel("")
        ax_hm.set_ylabel("")
        plt.xticks(rotation=20, ha="right", fontsize=10)
        plt.yticks(rotation=0, fontsize=10)
        fig_hm.tight_layout()
        st.pyplot(fig_hm)
        plt.close(fig_hm)

    st.divider()
    c1, c2 = st.columns([1.15, 1])

    with c1:
        st.subheader("② 회수 등급별 사유 비중 % (Matplotlib)")
        df_g = df[df["GRADE_CLEAN"].isin(["1등급", "2등급", "3등급"])]
        if not df_g.empty:
            ct_g = pd.crosstab(df_g["GRADE_CLEAN"], df_g["REASON_CAT"], normalize="index") * 100
            grade_idx = [g for g in ["1등급", "2등급", "3등급"] if g in ct_g.index]
            stack_cols = [
                c for c in [
                    "무등록·불법원료", "미생물·식중독균", "이물 혼입", "잔류농약·의약품",
                    "표시·기한 위반", "품질·함량 부적합", "화학적 위해·부정물질", "기타",
                ]
                if c in ct_g.columns
            ]
            ct_g = ct_g.reindex(index=grade_idx, columns=stack_cols, fill_value=0)

            fig_g, ax_g = plt.subplots(figsize=(7.5, 4.4))
            left = np.zeros(len(grade_idx))
            for col in stack_cols:
                vals = ct_g[col].values
                ax_g.barh(
                    grade_idx,
                    vals,
                    left=left,
                    label=col,
                    color=MPL_REASON_COLORS.get(col, "#888888"),
                    height=0.55,
                )
                for idx, (l_val, v_val) in enumerate(zip(left, vals)):
                    if v_val >= 10:
                        ax_g.text(
                            l_val + v_val / 2,
                            idx,
                            f"{v_val:.0f}%",
                            ha="center",
                            va="center",
                            color="white",
                            fontsize=9,
                            fontweight="bold",
                        )
                left += vals

            ax_g.invert_yaxis()
            ax_g.set_xlim(0, 100)
            ax_g.set_xlabel("비중 (%)", fontsize=10)
            ax_g.set_title("회수 등급별 사유 비중 (%)", fontsize=12, fontweight="bold", pad=10)
            ax_g.spines["top"].set_visible(False)
            ax_g.spines["right"].set_visible(False)
            ax_g.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.18),
                ncol=3,
                frameon=False,
                fontsize=8.5,
            )
            fig_g.tight_layout()
            st.pyplot(fig_g)
            plt.close(fig_g)
        else:
            st.info("1~3등급 데이터가 필터에 포함되어 있지 않습니다.")

    with c2:
        st.subheader("③ 1등급(최고위해) 회수 원인 순위 (Matplotlib)")
        df_g1 = df[df["GRADE_CLEAN"] == "1등급"]
        if not df_g1.empty:
            g1_cnt = df_g1["REASON_CAT"].value_counts()
            fig_g1, ax_g1 = plt.subplots(figsize=(6.8, 4.4))
            bars = ax_g1.barh(g1_cnt.index[::-1], g1_cnt.values[::-1], color="#C95A5A", height=0.6)
            for bar, v in zip(bars, g1_cnt.values[::-1]):
                pct = v / len(df_g1) * 100
                ax_g1.text(
                    v + max(g1_cnt.values) * 0.02,
                    bar.get_y() + bar.get_height() / 2,
                    f"{v}건 ({pct:.1f}%)",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                )
            ax_g1.set_xlim(0, g1_cnt.max() * 1.32)
            ax_g1.set_xlabel("1등급 회수 건수 (건)", fontsize=10)
            ax_g1.set_title(f"1등급(최고위해) 회수 원인 순위 (총 {len(df_g1)}건)", fontsize=12, fontweight="bold", pad=10)
            ax_g1.spines["top"].set_visible(False)
            ax_g1.spines["right"].set_visible(False)
            fig_g1.tight_layout()
            st.pyplot(fig_g1)
            plt.close(fig_g1)
        else:
            st.info("현재 필터에 1등급 데이터가 없습니다.")

    st.divider()
    st.subheader("④ 식품 유형 → 위해 사유 → 회수 등급 통합 흐름 (Plotly 인터랙티브 Sankey)")
    st.caption("위 3개 차트의 관계를 한 번에 연결해 탐색할 수 있습니다. 노드나 흐름에 마우스를 올려 세부 건수를 확인하세요.")

    df_sk = df[df["PRDLST_TYPE_CLEAN"].isin(top_types_hm)].copy()
    if not df_sk.empty:
        types_list = df_sk["PRDLST_TYPE_CLEAN"].value_counts().index.tolist()
        reasons_list = [r for r in REASON_ORDER if r in df_sk["REASON_CAT"].unique()]
        grades_list = [g for g in GRADE_ORDER if g in df_sk["GRADE_CLEAN"].unique()]

        node_keys = (
            [("T", t) for t in types_list]
            + [("R", r) for r in reasons_list]
            + [("G", g) for g in grades_list]
        )
        node_labels = types_list + reasons_list + grades_list
        node_colors = (
            ["#5C768D"] * len(types_list)
            + [MPL_REASON_COLORS.get(r, "#888888") for r in reasons_list]
            + [GRADE_COLORS.get(g, "#888888") for g in grades_list]
        )
        key_to_idx = {k: i for i, k in enumerate(node_keys)}

        link_src, link_tgt, link_val = [], [], []
        for _, row in df_sk.groupby(["PRDLST_TYPE_CLEAN", "REASON_CAT"]).size().reset_index(name="cnt").iterrows():
            link_src.append(key_to_idx[("T", row["PRDLST_TYPE_CLEAN"])])
            link_tgt.append(key_to_idx[("R", row["REASON_CAT"])])
            link_val.append(int(row["cnt"]))

        for _, row in df_sk.groupby(["REASON_CAT", "GRADE_CLEAN"]).size().reset_index(name="cnt").iterrows():
            link_src.append(key_to_idx[("R", row["REASON_CAT"])])
            link_tgt.append(key_to_idx[("G", row["GRADE_CLEAN"])])
            link_val.append(int(row["cnt"]))

        fig_sankey = go.Figure(
            data=[
                go.Sankey(
                    node=dict(
                        pad=16,
                        thickness=18,
                        line=dict(color="white", width=0.5),
                        label=node_labels,
                        color=node_colors,
                    ),
                    link=dict(
                        source=link_src,
                        target=link_tgt,
                        value=link_val,
                        color="rgba(160, 175, 190, 0.35)",
                    ),
                )
            ]
        )
        fig_sankey.update_layout(height=440, margin=dict(l=10, r=10, t=20, b=10), font=dict(size=12))
        st.plotly_chart(fig_sankey, use_container_width=True)

# ==================== TAB 2: 데이터 특징·한계 & 결론의 반전 ====================
with tab2:
    st.subheader("① 연도별 식품 회수·판매중지 공고 건수 — 기간 편중 확인 (Matplotlib)")
    st.caption("기간 편중과 반전 구조를 정확히 비교하기 위해 이 탭의 기간 대조 차트는 **전체 연도(2013~2026)** 기준으로 표시됩니다.")

    if not df_all_years.empty:
        year_counts = df_all_years["YEAR"].value_counts().sort_index()
        total_yr = int(year_counts.sum())
        bar_colors = ["#D9534F" if y >= 2025 else "#B0B8C1" for y in year_counts.index]

        fig_yr_mpl, ax_yr_mpl = plt.subplots(figsize=(10.5, 4.3))
        bars = ax_yr_mpl.bar(year_counts.index.astype(str), year_counts.values, color=bar_colors, width=0.6)
        for bar, v in zip(bars, year_counts.values):
            pct = v / total_yr * 100
            ax_yr_mpl.text(
                bar.get_x() + bar.get_width() / 2,
                v + max(year_counts.values) * 0.02,
                f"{v}건\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax_yr_mpl.set_title(f"연도별 식품 회수·판매중지 공고 건수 (총 {total_yr:,}건)", fontsize=13, fontweight="bold", pad=12)
        ax_yr_mpl.set_xlabel("등록 연도 (CRET_DTM 기준)", fontsize=10.5)
        ax_yr_mpl.set_ylabel("공고 건수 (건)", fontsize=10.5)
        ax_yr_mpl.set_ylim(0, year_counts.max() * 1.24)
        ax_yr_mpl.spines["top"].set_visible(False)
        ax_yr_mpl.spines["right"].set_visible(False)
        fig_yr_mpl.tight_layout()
        st.pyplot(fig_yr_mpl)
        plt.close(fig_yr_mpl)

        rec_df = df_all_years[df_all_years["YEAR"] >= 2025]
        past_df = df_all_years[df_all_years["YEAR"] < 2025]
        recent_n = len(rec_df)
        recent_pct = recent_n / total_yr * 100
        rec_micro = int((rec_df["REASON_CAT"] == "미생물·식중독균").sum())
        rec_foreign = int((rec_df["REASON_CAT"] == "이물 혼입").sum())
        rec_hygiene_pct = (rec_micro + rec_foreign) / recent_n * 100 if recent_n else 0
        past_illegal = int((past_df["REASON_CAT"] == "무등록·불법원료").sum())
        past_illegal_pct = past_illegal / len(past_df) * 100 if len(past_df) else 0

        b1, b2, b3 = st.columns(3)
        b1.metric("최근 2년(2025~2026) 편중도", f"{recent_pct:.1f}%", f"{recent_n}건 / 전체 {total_yr}건")
        b2.metric("최근 2년 내 미생물·이물 비중", f"{rec_hygiene_pct:.1f}%", f"미생물 {rec_micro}건 + 이물 {rec_foreign}건")
        b3.metric("과거(2013~2024) 무등록·불법원료 비중", f"{past_illegal_pct:.1f}%", f"{past_illegal}건 / 과거 {len(past_df)}건")

        st.divider()
        st.subheader("② 데이터의 특징을 보니 생긴 반전: 단기 체감(위생·이물) vs 장기 위험(무허가 제조)")

        p1, p2 = st.columns(2)
        with p1:
            p_ct = pd.crosstab(df_all_years["PERIOD_GROUP"], df_all_years["REASON_CAT"], normalize="index") * 100
            p_cnt = pd.crosstab(df_all_years["PERIOD_GROUP"], df_all_years["REASON_CAT"])
            p_order = [p for p in ["과거 기간 (2013~2024)", "최근 2년 (2025~2026)"] if p in p_ct.index]
            p_ct = p_ct.reindex(p_order)

            fig_p_comp = go.Figure()
            for r in [x for x in REASON_ORDER if x in p_ct.columns]:
                vals = p_ct[r].values
                cnts = p_cnt.reindex(p_order)[r].values
                fig_p_comp.add_trace(
                    go.Bar(
                        x=p_order,
                        y=vals,
                        name=r,
                        marker_color=MPL_REASON_COLORS.get(r, "#888"),
                        text=[f"{v:.1f}%" if v >= 7 else "" for v in vals],
                        textposition="inside",
                        customdata=cnts,
                        hovertemplate=f"{r}<br>%{{x}}: %{{y:.1f}}% (%{{customdata}}건)<extra></extra>",
                    )
                )
            fig_p_comp.update_layout(
                title="기간별 위해 사유 구성 비교 (%)",
                barmode="stack",
                height=410,
                yaxis=dict(title="기간 내 비중 (%)", range=[0, 100]),
                legend=dict(orientation="h", y=-0.28, xanchor="center", x=0.5),
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_p_comp, use_container_width=True)

        with p2:
            conc_df = (
                df_all_years[df_all_years["REASON_CAT"] != "기타"]
                .groupby("REASON_CAT", as_index=False)
                .agg(
                    전체건수=("PRDTNM", "count"),
                    최근2년건수=("YEAR", lambda s: int((s >= 2025).sum())),
                    과거건수=("YEAR", lambda s: int((s < 2025).sum())),
                )
            )
            if not conc_df.empty:
                conc_df["최근 2년 집중도(%)"] = (conc_df["최근2년건수"] / conc_df["전체건수"] * 100).round(1)
                conc_df["라벨"] = conc_df.apply(
                    lambda r: f"{r['최근 2년 집중도(%)']:.1f}% ({r['최근2년건수']}/{r['전체건수']}건)", axis=1
                )
                conc_df = conc_df.sort_values("최근 2년 집중도(%)", ascending=True)

                fig_conc = px.bar(
                    conc_df,
                    x="최근 2년 집중도(%)",
                    y="REASON_CAT",
                    orientation="h",
                    text="라벨",
                    color="최근 2년 집중도(%)",
                    color_continuous_scale="RdBu_r",
                    range_color=[30, 100],
                    hover_data={"과거건수": True, "최근2년건수": True, "전체건수": True},
                    labels={"REASON_CAT": ""},
                )
                fig_conc.add_vline(
                    x=recent_pct,
                    line_dash="dash",
                    line_color="#444",
                    annotation_text=f"전체 평균 {recent_pct:.1f}%",
                )
                fig_conc.update_traces(textposition="outside")
                fig_conc.update_layout(
                    title="위해 사유별 '최근 2년(2025~2026)' 집중도 (%)",
                    height=410,
                    xaxis=dict(range=[0, 132]),
                    coloraxis_showscale=False,
                    margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_conc, use_container_width=True)

        st.success(
            "**📌 수정된 결론 (균형 잡힌 정책 제언):** "
            "전체 누적(389건)만 보면 1등급 최다 원인인 **무등록·불법원료**가 가장 두드러지지만, 연도 분포를 확인하면 **이물 혼입(96.2%)과 미생물·식중독균(80.0%)은 최근 2년(2025~2026)에 급격히 집중된 핵심 회수 사유**입니다. "
            "반면 **무등록·불법원료는 2013년부터 꾸준히 1등급 위해를 일으켜 온 장기적 원인(과거 60.6% · 최근 39.4%)**입니다. "
            "따라서 **위생·이물 관리에 집중하는 동시에, 무허가 제조를 막는 제도적 보완이 병행**되어야 합니다."
        )

        st.divider()
        st.subheader("③ 데이터 한계점 2: 비정형 서술형 텍스트(161종)의 범주화 필요성")
        st.caption(
            f"원본 데이터의 회수 사유(`RTRVLPRVNS`)는 표준 코드가 아닌 **총 {df_raw['RTRVLPRVNS'].nunique()}종의 서술형 텍스트**로 기록되어 있어, "
            "데이터 규모가 커질수록 표준 위반 코드화 또는 자동 분류 체계가 필요합니다."
        )
        sample_unstructured = (
            df_raw[["PRDTNM", "RTRVLPRVNS", "REASON_CAT", "GRADE_CLEAN"]]
            .drop_duplicates(subset=["RTRVLPRVNS"])
            .head(12)
            .rename(columns={
                "PRDTNM": "제품명 예시",
                "RTRVLPRVNS": "원본 서술형 회수사유 (비정형)",
                "REASON_CAT": "정제된 7대 범주",
                "GRADE_CLEAN": "등급",
            })
        )
        st.dataframe(sample_unstructured, use_container_width=True, hide_index=True)

# ==================== TAB 3: 인허가 이중 검증 & 시계열/계절성 ====================
with tab3:
    st.subheader("① 텍스트 분류 없는 이중 검증: 인허가·품목보고 보유 여부별 회수 등급 (Plotly)")
    st.info(
        "💡 서술형 사유 키워드 분류에 의존하지 않고 식약처 원본 행정 컬럼(`LCNS_NO`, `PRDLST_REPORT_NO`)만 비교해도, "
        "**인허가번호 미보유 건의 1등급 비중이 압도적으로 높음**을 독립적으로 검증할 수 있습니다."
    )

    v1, v2 = st.columns(2)
    with v1:
        lcns_ct = pd.crosstab(df["LCNS_STATUS"], df["GRADE_CLEAN"], normalize="index") * 100
        lcns_cnt = pd.crosstab(df["LCNS_STATUS"], df["GRADE_CLEAN"])
        fig_lcns = go.Figure()
        for g in [x for x in GRADE_ORDER if x in lcns_ct.columns]:
            fig_lcns.add_trace(
                go.Bar(
                    x=lcns_ct.index,
                    y=lcns_ct[g],
                    name=g,
                    marker_color=GRADE_COLORS.get(g, "#888"),
                    text=[f"{v:.1f}%" if v >= 7 else "" for v in lcns_ct[g]],
                    textposition="inside",
                    customdata=lcns_cnt[g],
                    hovertemplate=f"{g}<br>%{{x}}: %{{y:.1f}}% (%{{customdata}}건)<extra></extra>",
                )
            )
        fig_lcns.update_layout(
            title="인허가번호(LCNS_NO) 보유 여부별 등급 구성 (%)",
            barmode="stack",
            height=360,
            yaxis=dict(title="비중 (%)", range=[0, 100]),
            legend=dict(orientation="h", y=-0.22),
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_lcns, use_container_width=True)

    with v2:
        rep_ct = pd.crosstab(df["REPORT_STATUS"], df["GRADE_CLEAN"], normalize="index") * 100
        rep_cnt = pd.crosstab(df["REPORT_STATUS"], df["GRADE_CLEAN"])
        fig_rep = go.Figure()
        for g in [x for x in GRADE_ORDER if x in rep_ct.columns]:
            fig_rep.add_trace(
                go.Bar(
                    x=rep_ct.index,
                    y=rep_ct[g],
                    name=g,
                    marker_color=GRADE_COLORS.get(g, "#888"),
                    text=[f"{v:.1f}%" if v >= 7 else "" for v in rep_ct[g]],
                    textposition="inside",
                    customdata=rep_cnt[g],
                    hovertemplate=f"{g}<br>%{{x}}: %{{y:.1f}}% (%{{customdata}}건)<extra></extra>",
                )
            )
        fig_rep.update_layout(
            title="품목제조보고번호(PRDLST_REPORT_NO) 보유 여부별 등급 구성 (%)",
            barmode="stack",
            height=360,
            yaxis=dict(title="비중 (%)", range=[0, 100]),
            legend=dict(orientation="h", y=-0.22),
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_rep, use_container_width=True)

    st.divider()
    st.subheader("② 연도별 위해 사유 누적 추이 (Plotly)")
    yr_reason = df.groupby(["YEAR", "REASON_CAT"]).size().reset_index(name="건수")
    yr_reason["YEAR_STR"] = yr_reason["YEAR"].astype(str)
    fig_yr = px.bar(
        yr_reason,
        x="YEAR_STR",
        y="건수",
        color="REASON_CAT",
        color_discrete_map=MPL_REASON_COLORS,
        category_orders={"REASON_CAT": REASON_ORDER},
        labels={"YEAR_STR": "등록 연도 (CRET_DTM 기준)", "건수": "공고 건수 (건)", "REASON_CAT": "위해 사유"},
    )
    fig_yr.update_layout(
        height=370,
        barmode="stack",
        legend=dict(orientation="h", y=-0.25, xanchor="center", x=0.5),
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_yr, use_container_width=True)

    st.divider()
    st.subheader("③ 월별 계절성 검증: '여름철 식중독' 통념 vs '무등록·불법원료' 연중 발생 (Plotly)")
    months = list(range(1, 13))
    m_all = df.groupby("MONTH").size().reindex(months, fill_value=0)
    m_micro = df[df["REASON_CAT"] == "미생물·식중독균"].groupby("MONTH").size().reindex(months, fill_value=0)
    m_illegal = df[df["REASON_CAT"] == "무등록·불법원료"].groupby("MONTH").size().reindex(months, fill_value=0)
    m_foreign = df[df["REASON_CAT"] == "이물 혼입"].groupby("MONTH").size().reindex(months, fill_value=0)

    month_labels = [f"{m}월" for m in months]
    fig_month = go.Figure()
    fig_month.add_trace(go.Bar(x=month_labels, y=m_all.values, name="전체 회수", marker_color="rgba(180, 190, 200, 0.45)"))
    fig_month.add_trace(go.Scatter(x=month_labels, y=m_micro.values, name="미생물·식중독균", mode="lines+markers", line=dict(color="#FF7F0E", width=3)))
    fig_month.add_trace(go.Scatter(x=month_labels, y=m_illegal.values, name="무등록·불법원료", mode="lines+markers", line=dict(color="#D94848", width=3)))
    fig_month.add_trace(go.Scatter(x=month_labels, y=m_foreign.values, name="이물 혼입", mode="lines+markers", line=dict(color="#59A14F", width=2, dash="dot")))
    fig_month.update_layout(
        height=350,
        xaxis_title="공고 등록 월 (1~12월)",
        yaxis_title="회수 건수 (건)",
        legend=dict(orientation="h", y=-0.22, xanchor="center", x=0.5),
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_month, use_container_width=True)

# ==================== TAB 4: 세부 품목 · 지역 · 반복 업체 ====================
with tab4:
    st.subheader("① 식품 유형 → 122개 세부 품목 계층형 트리맵 (클릭하여 확대 탐색)")
    st.caption("면적은 **회수 건수**, 색상이 진한 붉은색일수록 해당 세부 품목의 **1등급(최고위해) 비중(%)**이 높습니다.")

    tree_df = (
        df.groupby(["PRDLST_TYPE_CLEAN", "PRDLST_CD_NM"], as_index=False)
        .agg(건수=("PRDTNM", "count"), 일등급건수=("GRADE_CLEAN", lambda s: (s == "1등급").sum()))
    )
    tree_df["1등급 비중(%)"] = (tree_df["일등급건수"] / tree_df["건수"] * 100).round(1)

    fig_tree = px.treemap(
        tree_df,
        path=[px.Constant("전체 식품 회수"), "PRDLST_TYPE_CLEAN", "PRDLST_CD_NM"],
        values="건수",
        color="1등급 비중(%)",
        color_continuous_scale="YlOrRd",
        range_color=[0, 100],
        hover_data={"건수": True, "일등급건수": True, "1등급 비중(%)": ":.1f"},
    )
    fig_tree.update_traces(textinfo="label+value")
    fig_tree.update_layout(height=500, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_tree, use_container_width=True)

    st.divider()
    r1, r2 = st.columns(2)

    with r1:
        st.subheader("② 시/도별 회수 건수 및 1등급 비중")
        reg_df = (
            df.groupby("REGION", as_index=False)
            .agg(건수=("PRDTNM", "count"), 일등급건수=("GRADE_CLEAN", lambda s: (s == "1등급").sum()))
            .sort_values("건수", ascending=False)
        )
        reg_df["1등급 비중(%)"] = (reg_df["일등급건수"] / reg_df["건수"] * 100).round(1)

        fig_reg = px.bar(
            reg_df,
            x="REGION",
            y="건수",
            color="1등급 비중(%)",
            color_continuous_scale="Reds",
            range_color=[0, 100],
            text="건수",
            hover_data={"일등급건수": True, "1등급 비중(%)": ":.1f"},
            labels={"REGION": "소재지 권역", "건수": "회수 건수 (건)"},
        )
        fig_reg.update_traces(textposition="outside")
        fig_reg.update_layout(height=400, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_reg, use_container_width=True)

    with r2:
        st.subheader("③ 반복 적발 업체 TOP 10 (등급별 구성)")
        top_comps = df["BSSHNM"].value_counts().head(10).index.tolist()
        comp_df = (
            df[df["BSSHNM"].isin(top_comps)]
            .groupby(["BSSHNM", "GRADE_CLEAN"])
            .size()
            .reset_index(name="건수")
        )
        fig_comp = px.bar(
            comp_df,
            x="건수",
            y="BSSHNM",
            color="GRADE_CLEAN",
            orientation="h",
            color_discrete_map=GRADE_COLORS,
            category_orders={"BSSHNM": top_comps, "GRADE_CLEAN": GRADE_ORDER},
            labels={"BSSHNM": "제조·수입업체명", "건수": "적발 건수 (건)", "GRADE_CLEAN": "회수 등급"},
        )
        fig_comp.update_layout(
            height=400,
            barmode="stack",
            yaxis=dict(autorange="reversed"),
            legend=dict(orientation="h", y=-0.22),
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_comp, use_container_width=True)

# ==================== TAB 5: 원문 키워드 & 제품 검색기 ====================
with tab5:
    st.subheader("① 서술형 회수사유(`RTRVLPRVNS`) 핵심 키워드 TOP 15")
    stopwords = {
        "기준", "규격", "부적합", "초과", "검출", "위반", "식품", "식품의", "및", "등", "하지",
        "아니한", "않고", "사용", "함유", "확인", "결과", "으로", "에서", "있는", "없는", "또는",
        "의한", "제품", "내용", "대상", "표시대상", "미표시", "기준규격", "식품을",
    }
    tokens = []
    for text in df["RTRVLPRVNS"].dropna().astype(str):
        for w in re.findall(r"[가-힣A-Za-z0-9\-]{2,}", text):
            if w not in stopwords and not w.isdigit():
                tokens.append(w)

    kw_top = Counter(tokens).most_common(15)
    if kw_top:
        kw_df = pd.DataFrame(kw_top, columns=["키워드", "출현 빈도"])
        fig_kw = px.bar(
            kw_df,
            x="출현 빈도",
            y="키워드",
            orientation="h",
            text="출현 빈도",
            color="출현 빈도",
            color_continuous_scale="Teal",
        )
        fig_kw.update_traces(textposition="outside")
        fig_kw.update_layout(
            height=380,
            yaxis=dict(categoryorder="total ascending", title=""),
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_kw, use_container_width=True)

    st.divider()
    st.subheader("② 회수 제품 실시간 검색 및 상세 정보 · 이미지 조회")
    search_q = st.text_input("검색어 입력 (제품명, 업체명, 회수 사유, 세부 품목명)", placeholder="예: 두부, 비타필, 쇳가루, 농약, 무등록")

    df_search = df.copy()
    if search_q.strip():
        q = search_q.strip()
        mask = (
            df_search["PRDTNM"].astype(str).str.contains(q, case=False, na=False)
            | df_search["BSSHNM"].astype(str).str.contains(q, case=False, na=False)
            | df_search["RTRVLPRVNS"].astype(str).str.contains(q, case=False, na=False)
            | df_search["PRDLST_CD_NM"].astype(str).str.contains(q, case=False, na=False)
        )
        df_search = df_search[mask]

    st.caption(f"검색 결과: **{len(df_search):,}건**")

    display_cols = {
        "CRET_DTM": "등록일시",
        "GRADE_CLEAN": "등급",
        "PRDLST_TYPE_CLEAN": "식품유형",
        "PRDLST_CD_NM": "세부품목",
        "PRDTNM": "제품명",
        "REASON_CAT": "분류범주",
        "RTRVLPRVNS": "회수사유 원문",
        "BSSHNM": "업체명",
        "REGION": "지역",
        "LCNS_STATUS": "인허가여부",
    }
    table_df = df_search[list(display_cols.keys())].rename(columns=display_cols).copy()
    table_df["등록일시"] = table_df["등록일시"].astype(str).str.slice(0, 10)

    st.dataframe(table_df, use_container_width=True, height=340, hide_index=True)

    csv_bytes = table_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📥 현재 검색 결과 CSV 다운로드",
        data=csv_bytes,
        file_name="filtered_I0490_recall.csv",
        mime="text/csv",
    )

    if not df_search.empty:
        st.markdown("#### 🖼️ 개별 회수 제품 상세 카드")
        options = df_search.index.tolist()
        selected_idx = st.selectbox(
            "상세 확인할 제품을 선택하세요",
            options=options,
            format_func=lambda idx: f"[{df_search.loc[idx, 'GRADE_CLEAN']}] {df_search.loc[idx, 'PRDTNM']} — {df_search.loc[idx, 'BSSHNM']} ({str(df_search.loc[idx, 'CRET_DTM'])[:10]})",
        )
        row = df_search.loc[selected_idx]
        d1, d2 = st.columns([1.6, 1])
        with d1:
            st.markdown(f"**제품명:** {row['PRDTNM']} (`{row['PRDLST_CD_NM']}` / `{row['PRDLST_TYPE_CLEAN']}`)")
            st.markdown(f"**회수 등급 / 범주:** `{row['GRADE_CLEAN']}` · `{row['REASON_CAT']}`")
            st.markdown(f"**회수 사유 원문:** {row['RTRVLPRVNS']}")
            st.markdown(f"**업체명 / 소재지:** {row['BSSHNM']} ({row['ADDR']})")
            st.markdown(f"**인허가번호 / 품목보고번호:** {row['LCNS_STATUS']} / {row['REPORT_STATUS']}")
            st.markdown(f"**유통·소비기한 / 포장단위:** {row['DISTBTMLMT']} / {row['FRMLCUNIT']}")
            st.markdown(f"**회수 방법:** {row['RTRVLPLANDOC_RTRVLMTHD']}")
        with d2:
            if row["FIRST_IMG"]:
                try:
                    st.image(row["FIRST_IMG"], caption="식약처 등록 회수 제품 이미지", use_container_width=True)
                except Exception:
                    st.info("이미지를 직접 불러오지 못했습니다.")
                st.link_button("🔗 식약처 원본 제품 이미지 보기", row["FIRST_IMG"])
            else:
                st.info("등록된 제품 이미지가 없습니다.")
