import glob
import os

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
        lambda y: "최근 2년 (2025~2026)" if y >= 2025 else "과거 (2013~2024)"
    )
    df["PRDLST_TYPE_CLEAN"] = df["PRDLST_TYPE"].fillna("미분류(무등록 등)")
    df["GRADE_CLEAN"] = df["RTRVL_GRDCD_NM"].fillna("등급미상")
    df["REASON_CAT"] = df["RTRVLPRVNS"].apply(classify_reason)
    df["REGION"] = df["ADDR"].apply(normalize_region)
    df["FIRST_IMG"] = df["IMG_FILE_PATH"].apply(
        lambda x: str(x).split(",")[0].strip() if pd.notna(x) and str(x).strip() else ""
    )
    return df


df_raw = load_data()

# ---------- 2. 사이드바 전역 필터 ----------
st.sidebar.title("🎛️ 분석 필터")
st.sidebar.caption("식약처 식품안전나라 Open API (`I0490.csv`, 총 389건)")

min_year, max_year = int(df_raw["YEAR"].min()), int(df_raw["YEAR"].max())

period_mode = st.sidebar.radio(
    "기간 선택",
    ["전체 기간 (2013~2026)", "최근 2년 (2025~2026)", "과거 기간 (2013~2024)", "직접 설정"],
    index=0,
)

if period_mode == "전체 기간 (2013~2026)":
    year_range = (min_year, max_year)
elif period_mode == "최근 2년 (2025~2026)":
    year_range = (2025, max_year)
elif period_mode == "과거 기간 (2013~2024)":
    year_range = (min_year, 2024)
else:
    year_range = st.sidebar.slider("연도 범위", min_year, max_year, (min_year, max_year))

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

# ---------- 3. 헤더 및 핵심 KPI ----------
st.title("🔍 뉴스 속 위생 불량, 가장 위험한 식품 사고일까?")
st.caption("식약처 식품 회수·판매중지 공공데이터(`I0490.csv`) 기반 식품 유형 · 등급 · 시계열 · 세부 품목 · 지역 다차원 분석")

if df.empty:
    st.warning("선택한 필터 조건에 해당하는 데이터가 없습니다. 좌측 사이드바에서 조건을 조정해 주세요.")
    st.stop()

total_n = len(df)
g1_n = int((df["GRADE_CLEAN"] == "1등급").sum())
hygiene_n = int(df["REASON_CAT"].isin(["미생물·식중독균", "이물 혼입"]).sum())
top_reason = df["REASON_CAT"].value_counts().index[0]
top_reason_cnt = int(df["REASON_CAT"].value_counts().iloc[0])

k1, k2, k3, k4 = st.columns(4)
k1.metric("선택 조건 회수 건수", f"{total_n:,}건", f"전체 대비 {total_n / len(df_raw) * 100:.1f}%")
k2.metric("1등급 (최고위해)", f"{g1_n:,}건", f"비중 {g1_n / total_n * 100:.1f}%", delta_color="inverse")
k3.metric("미생물 + 이물 합계", f"{hygiene_n:,}건", f"비중 {hygiene_n / total_n * 100:.1f}%")
k4.metric("최다 위해 사유", top_reason, f"{top_reason_cnt}건 ({top_reason_cnt / total_n * 100:.1f}%)")

# ---------- 4. 3개 핵심 탭 (중복 없는 1차트 1인사이트) ----------
tab1, tab2, tab3 = st.tabs([
    "📊 1. 핵심 구조 & 통념 검증",
    "⏳ 2. 시계열 · 데이터 한계 & 반전",
    "🔎 3. 세부 품목 · 지역 · 제품 검색",
])

# ==================== TAB 1: 기존 핵심 3종 (Seaborn + Matplotlib) ====================
with tab1:
    st.subheader("① 식품 유형별 위해 요인 구조 (유형 내 비중 % 히트맵)")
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

        fig_hm, ax_hm = plt.subplots(figsize=(11, 4.8))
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
        st.subheader("② 회수 등급별 사유 비중 (%)")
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

            fig_g, ax_g = plt.subplots(figsize=(7.2, 4.2))
            left = np.zeros(len(grade_idx))
            for col in stack_cols:
                vals = ct_g[col].values
                ax_g.barh(grade_idx, vals, left=left, label=col, color=MPL_REASON_COLORS.get(col, "#888"), height=0.55)
                for idx, (l_val, v_val) in enumerate(zip(left, vals)):
                    if v_val >= 10:
                        ax_g.text(l_val + v_val / 2, idx, f"{v_val:.0f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
                left += vals

            ax_g.invert_yaxis()
            ax_g.set_xlim(0, 100)
            ax_g.set_xlabel("비중 (%)", fontsize=10)
            ax_g.spines["top"].set_visible(False)
            ax_g.spines["right"].set_visible(False)
            ax_g.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8.5)
            fig_g.tight_layout()
            st.pyplot(fig_g)
            plt.close(fig_g)
        else:
            st.info("1~3등급 데이터가 필터에 포함되어 있지 않습니다.")

    with c2:
        st.subheader("③ 1등급(최고위해) 회수 원인 순위")
        df_g1 = df[df["GRADE_CLEAN"] == "1등급"]
        if not df_g1.empty:
            g1_cnt = df_g1["REASON_CAT"].value_counts()
            fig_g1, ax_g1 = plt.subplots(figsize=(6.6, 4.2))
            bars = ax_g1.barh(g1_cnt.index[::-1], g1_cnt.values[::-1], color="#C95A5A", height=0.6)
            for bar, v in zip(bars, g1_cnt.values[::-1]):
                pct = v / len(df_g1) * 100
                ax_g1.text(v + max(g1_cnt.values) * 0.02, bar.get_y() + bar.get_height() / 2, f"{v}건 ({pct:.1f}%)", va="center", fontsize=9.5, fontweight="bold")
            ax_g1.set_xlim(0, g1_cnt.max() * 1.32)
            ax_g1.set_xlabel(f"1등급 회수 건수 (총 {len(df_g1)}건)", fontsize=10)
            ax_g1.spines["top"].set_visible(False)
            ax_g1.spines["right"].set_visible(False)
            fig_g1.tight_layout()
            st.pyplot(fig_g1)
            plt.close(fig_g1)
        else:
            st.info("현재 필터에 1등급 데이터가 없습니다.")

# ==================== TAB 2: 시계열 · 데이터 한계 & 반전 ====================
with tab2:
    st.caption("기간 편중과 단기·장기 반전을 정확히 비교하기 위해 상단 두 차트는 **전체 연도(2013~2026)** 기준으로 표시됩니다.")

    if not df_all_years.empty:
        t2_left, t2_right = st.columns([1.05, 1])

        with t2_left:
            st.subheader("① 연도별 공고 건수 (최근 2년 편중)")
            year_counts = df_all_years["YEAR"].value_counts().sort_index()
            total_yr = int(year_counts.sum())
            bar_colors = ["#D9534F" if y >= 2025 else "#B0B8C1" for y in year_counts.index]

            fig_yr, ax_yr = plt.subplots(figsize=(7.5, 4.2))
            bars = ax_yr.bar(year_counts.index.astype(str), year_counts.values, color=bar_colors, width=0.62)
            for bar, v in zip(bars, year_counts.values):
                pct = v / total_yr * 100
                ax_yr.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + max(year_counts.values) * 0.02,
                    f"{v}\n({pct:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                )
            ax_yr.set_xlabel("등록 연도 (CRET_DTM)", fontsize=9.5)
            ax_yr.set_ylabel("공고 건수 (건)", fontsize=9.5)
            ax_yr.set_ylim(0, year_counts.max() * 1.25)
            ax_yr.spines["top"].set_visible(False)
            ax_yr.spines["right"].set_visible(False)
            plt.xticks(rotation=35, ha="right", fontsize=8.5)
            fig_yr.tight_layout()
            st.pyplot(fig_yr)
            plt.close(fig_yr)

        with t2_right:
            st.subheader("② 과거 vs 최근 2년 사유 비중 대조 (반전)")
            p_cnt = pd.crosstab(df_all_years["REASON_CAT"], df_all_years["PERIOD_GROUP"])
            p_pct = pd.crosstab(df_all_years["REASON_CAT"], df_all_years["PERIOD_GROUP"], normalize="columns") * 100
            periods = [p for p in ["과거 (2013~2024)", "최근 2년 (2025~2026)"] if p in p_pct.columns]

            rows = []
            for r in [x for x in REASON_ORDER if x in p_pct.index and x != "기타"]:
                for p in periods:
                    rows.append({
                        "위해사유": r,
                        "기간": p,
                        "비중(%)": round(p_pct.loc[r, p], 1),
                        "건수": int(p_cnt.loc[r, p]),
                    })

            if rows:
                comp_df = pd.DataFrame(rows)
                fig_comp = px.bar(
                    comp_df,
                    x="위해사유",
                    y="비중(%)",
                    color="기간",
                    barmode="group",
                    text="비중(%)",
                    hover_data={"건수": True, "비중(%)": ":.1f"},
                    color_discrete_map={
                        "과거 (2013~2024)": "#B0B8C1",
                        "최근 2년 (2025~2026)": "#D9534F",
                    },
                )
                fig_comp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_comp.update_layout(
                    height=405,
                    xaxis_title="",
                    yaxis=dict(title="기간 내 비중 (%)", range=[0, comp_df["비중(%)"].max() * 1.25]),
                    xaxis=dict(tickangle=-25),
                    legend=dict(orientation="h", y=1.12, xanchor="right", x=1, title=""),
                    margin=dict(l=10, r=10, t=25, b=10),
                )
                st.plotly_chart(fig_comp, use_container_width=True)

        st.success(
            "**📌 데이터 특징에 따른 수정된 결론:** "
            "전체 누적에서는 1등급 주범인 **무등록·불법원료**가 부각되지만(과거 39.8%), 최근 2년(전체 공고의 72.2%)만 보면 **미생물(24.2%)·이물 혼입(17.8%)이 42.0%**로 급증했습니다. "
            "따라서 **최근 급증한 위생·이물 관리에 집중하는 동시에, 장기적 1등급 원인인 무허가 제조를 차단하는 제도적 보완이 병행**되어야 합니다."
        )

    st.divider()
    st.subheader("③ 월별 계절성 검증: '여름철 식중독' 통념 확인")
    months = list(range(1, 13))
    m_all = df.groupby("MONTH").size().reindex(months, fill_value=0)
    m_micro = df[df["REASON_CAT"] == "미생물·식중독균"].groupby("MONTH").size().reindex(months, fill_value=0)
    m_illegal = df[df["REASON_CAT"] == "무등록·불법원료"].groupby("MONTH").size().reindex(months, fill_value=0)
    m_foreign = df[df["REASON_CAT"] == "이물 혼입"].groupby("MONTH").size().reindex(months, fill_value=0)

    month_labels = [f"{m}월" for m in months]
    fig_month = go.Figure()
    fig_month.add_trace(go.Bar(x=month_labels, y=m_all.values, name="전체 회수", marker_color="rgba(180, 190, 200, 0.4)"))
    fig_month.add_trace(go.Scatter(x=month_labels, y=m_micro.values, name="미생물·식중독균", mode="lines+markers", line=dict(color="#FF7F0E", width=3)))
    fig_month.add_trace(go.Scatter(x=month_labels, y=m_illegal.values, name="무등록·불법원료", mode="lines+markers", line=dict(color="#D9534F", width=3)))
    fig_month.add_trace(go.Scatter(x=month_labels, y=m_foreign.values, name="이물 혼입", mode="lines+markers", line=dict(color="#59A14F", width=2, dash="dot")))
    fig_month.update_layout(
        height=330,
        xaxis_title="공고 등록 월 (1~12월)",
        yaxis_title="회수 건수 (건)",
        legend=dict(orientation="h", y=1.12, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=25, b=10),
    )
    st.plotly_chart(fig_month, use_container_width=True)

    with st.expander(f"📝 데이터 한계점 참고: 비정형 서술형 회수사유 원문 예시 (총 {df_raw['RTRVLPRVNS'].nunique()}종 → 7대 범주 정제)"):
        sample_raw = (
            df_raw[["PRDTNM", "RTRVLPRVNS", "REASON_CAT", "GRADE_CLEAN"]]
            .drop_duplicates(subset=["RTRVLPRVNS"])
            .head(10)
            .rename(columns={"PRDTNM": "제품명", "RTRVLPRVNS": "원본 서술형 사유", "REASON_CAT": "정제 범주", "GRADE_CLEAN": "등급"})
        )
        st.dataframe(sample_raw, use_container_width=True, hide_index=True)

# ==================== TAB 3: 세부 품목 · 지역 · 제품 검색 ====================
with tab3:
    st.subheader("① 식품 유형 → 122개 세부 품목 계층형 트리맵 (클릭하여 확대 탐색)")
    st.caption("사각형 크기는 **회수 건수**, 붉은색이 진할수록 해당 세부 품목의 **1등급 비중(%)**이 높습니다.")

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
    fig_tree.update_layout(height=450, margin=dict(l=10, r=10, t=15, b=10))
    st.plotly_chart(fig_tree, use_container_width=True)

    st.divider()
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
    fig_reg.update_layout(
        height=350,
        yaxis=dict(range=[0, reg_df["건수"].max() * 1.18]),
        margin=dict(l=10, r=10, t=15, b=10),
    )
    st.plotly_chart(fig_reg, use_container_width=True)

    st.divider()
    st.subheader("③ 회수 제품 실시간 검색 및 상세 조회")
    search_q = st.text_input("검색어 입력 (제품명, 업체명, 회수 사유, 세부 품목명)", placeholder="예: 두부, 쇳가루, 농약, 무등록")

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
    }
    table_df = df_search[list(display_cols.keys())].rename(columns=display_cols).copy()
    table_df["등록일시"] = table_df["등록일시"].astype(str).str.slice(0, 10)

    st.dataframe(table_df, use_container_width=True, height=300, hide_index=True)

    csv_bytes = table_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("📥 검색 결과 CSV 다운로드", data=csv_bytes, file_name="filtered_I0490_recall.csv", mime="text/csv")

    if not df_search.empty:
        with st.expander("🖼️ 개별 회수 제품 상세 정보 & 식약처 이미지 보기"):
            selected_idx = st.selectbox(
                "제품 선택",
                options=df_search.index.tolist(),
                format_func=lambda idx: f"[{df_search.loc[idx, 'GRADE_CLEAN']}] {df_search.loc[idx, 'PRDTNM']} — {df_search.loc[idx, 'BSSHNM']} ({str(df_search.loc[idx, 'CRET_DTM'])[:10]})",
            )
            row = df_search.loc[selected_idx]
            d1, d2 = st.columns([1.6, 1])
            with d1:
                st.markdown(f"**제품명:** {row['PRDTNM']} (`{row['PRDLST_CD_NM']}` / `{row['PRDLST_TYPE_CLEAN']}`)")
                st.markdown(f"**회수 등급 / 범주:** `{row['GRADE_CLEAN']}` · `{row['REASON_CAT']}`")
                st.markdown(f"**회수 사유 원문:** {row['RTRVLPRVNS']}")
                st.markdown(f"**업체명 / 소재지:** {row['BSSHNM']} ({row['ADDR']})")
                st.markdown(f"**소비기한 / 포장단위:** {row['DISTBTMLMT']} / {row['FRMLCUNIT']}")
                st.markdown(f"**회수 방법:** {row['RTRVLPLANDOC_RTRVLMTHD']}")
            with d2:
                if row["FIRST_IMG"]:
                    try:
                        st.image(row["FIRST_IMG"], caption="식약처 등록 제품 이미지", use_container_width=True)
                    except Exception:
                        st.info("이미지를 직접 표시하지 못했습니다.")
                    st.link_button("🔗 원본 이미지 열기", row["FIRST_IMG"])
                else:
                    st.info("등록된 제품 이미지가 없습니다.")
