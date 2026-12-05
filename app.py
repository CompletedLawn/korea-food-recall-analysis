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
    nanum_files = glob.glob("/usr/share/fonts/**/*Nanum*.ttf", recursive=True)
    if nanum_files:
        for path in nanum_files:
            fm.fontManager.addfont(path)
        preferred = [p for p in nanum_files if os.path.basename(p) == "NanumGothic.ttf"]
        target = preferred[0] if preferred else nanum_files[0]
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


@st.cache_data
def load_data() -> pd.DataFrame:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "I0490.csv")
    df = pd.read_csv(csv_path, encoding="utf-8")
    try:
        df["CRET_DT"] = pd.to_datetime(df["CRET_DTM"], format="mixed", errors="coerce")
    except TypeError:
        df["CRET_DT"] = pd.to_datetime(df["CRET_DTM"], errors="coerce")
    df["YEAR"] = df["CRET_DT"].dt.year
    df["PERIOD_GROUP"] = df["YEAR"].apply(
        lambda y: "최근 2년 (2025-2026)" if y >= 2025 else "과거 (2013-2024)"
    )
    df["PRDLST_TYPE_CLEAN"] = df["PRDLST_TYPE"].fillna("미분류(무등록 등)")
    df["GRADE_CLEAN"] = df["RTRVL_GRDCD_NM"].fillna("등급미상")
    df["REASON_CAT"] = df["RTRVLPRVNS"].apply(classify_reason)
    df["HAS_LCNS"] = df["LCNS_NO"].notnull()
    df["HAS_REPORT"] = df["PRDLST_REPORT_NO"].notnull()
    df["HAS_BRCD"] = df["BRCDNO"].notnull()
    df["HAS_ALL_3"] = df["HAS_LCNS"] & df["HAS_REPORT"] & df["HAS_BRCD"]
    df["LCNS_STATUS"] = df["HAS_LCNS"].map({True: "보유", False: "미보유"})
    df["FIRST_IMG"] = df["IMG_FILE_PATH"].apply(
        lambda x: str(x).split(",")[0].strip() if pd.notna(x) and str(x).strip() else ""
    )
    return df


df_raw = load_data()

# ---------- 2. 사이드바 전역 필터 ----------
st.sidebar.title("분석 필터")
st.sidebar.caption("출처: 식약처 식품안전나라 Open API (I0490.csv, 총 389건)")

st.sidebar.info(
    "필터 적용 범위 안내\n\n"
    "1. 공고 기간 선택: 상단 KPI, Part 1 차트 3종, Part 3 차트 2종 및 제품 검색에 반영됩니다. "
    "(Part 2는 기간 비교를 위해 전체 연도 고정)\n\n"
    "2. 회수 등급 · 식품 유형 · 위해 사유: 상단 KPI와 Part 1, 2, 3의 모든 차트 및 제품 검색에 반영됩니다."
)

min_year, max_year = int(df_raw["YEAR"].min()), int(df_raw["YEAR"].max())

period_mode = st.sidebar.radio(
    "공고 기간 선택 (적용: KPI, Part 1, Part 3)",
    ["전체 기간 (2013-2026)", "최근 2년 집중 (2025-2026)", "과거 기간 (2013-2024)", "직접 설정"],
    index=0,
)

if period_mode == "전체 기간 (2013-2026)":
    year_range = (min_year, max_year)
elif period_mode == "최근 2년 집중 (2025-2026)":
    year_range = (2025, max_year)
elif period_mode == "과거 기간 (2013-2024)":
    year_range = (min_year, 2024)
else:
    year_range = st.sidebar.slider("연도 범위", min_year, max_year, (min_year, max_year))

st.sidebar.divider()
st.sidebar.caption("아래 3개 항목은 Part 1, 2, 3 모든 차트에 반영됩니다.")

available_grades = [g for g in GRADE_ORDER if g in df_raw["GRADE_CLEAN"].unique()]
selected_grades = st.sidebar.multiselect("회수 등급 (전체 탭 반영)", available_grades, default=available_grades)

available_types = df_raw["PRDLST_TYPE_CLEAN"].value_counts().index.tolist()
selected_types = st.sidebar.multiselect("식품 유형 (전체 탭 반영)", available_types, default=available_types)

available_reasons = [r for r in REASON_ORDER if r in df_raw["REASON_CAT"].unique()]
selected_reasons = st.sidebar.multiselect("위해 사유 범주 (전체 탭 반영)", available_reasons, default=available_reasons)

df_all_years = df_raw[
    df_raw["GRADE_CLEAN"].isin(selected_grades)
    & df_raw["PRDLST_TYPE_CLEAN"].isin(selected_types)
    & df_raw["REASON_CAT"].isin(selected_reasons)
].copy()

df = df_all_years[df_all_years["YEAR"].between(year_range[0], year_range[1])].copy()

# ---------- 3. 헤더 · 핵심 질문 · KPI ----------
st.title("뉴스 속 위생 불량, 가장 위험한 식품 사고일까?")
st.write(
    "핵심 질문 1: 식품 유형마다 자주 발생하는 회수 원인이 다른가?  |  "
    "핵심 질문 2: 실제로 이물·식중독균이 가장 치명적인 1등급 회수의 주요 사유일까?"
)

if df.empty:
    st.warning("선택한 필터 조건에 해당하는 데이터가 없습니다. 좌측 사이드바에서 조건을 조정해 주세요.")
    st.stop()

total_n = len(df)
df_g1_all = df[df["GRADE_CLEAN"] == "1등급"]
g1_n = len(df_g1_all)
g1_top_reason = df_g1_all["REASON_CAT"].value_counts().index[0] if g1_n > 0 else "해당 없음"
g1_top_cnt = int(df_g1_all["REASON_CAT"].value_counts().iloc[0]) if g1_n > 0 else 0
g1_top_pct = (g1_top_cnt / g1_n * 100) if g1_n > 0 else 0.0
hygiene_n = int(df["REASON_CAT"].isin(["미생물·식중독균", "이물 혼입"]).sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("선택 조건 회수 건수", f"{total_n:,}건", f"전체 389건 중 {total_n / len(df_raw) * 100:.1f}%")
k2.metric("1등급 (최고위해) 건수", f"{g1_n:,}건", f"비중 {g1_n / total_n * 100:.1f}%", delta_color="inverse")
k3.metric("1등급 최다 원인", g1_top_reason, f"{g1_top_cnt}건 ({g1_top_pct:.1f}%)" if g1_n > 0 else "-")
k4.metric("위생·이물(미생물+이물) 합계", f"{hygiene_n:,}건", f"비중 {hygiene_n / total_n * 100:.1f}%")

# ---------- 4. 3개 파트 ----------
tab1, tab2, tab3 = st.tabs([
    "Part 1. 핵심 질문 검증 (유형별 취약점 · 1등급 주범)",
    "Part 2. 데이터의 특징과 반전 (기간 편중 · 결론 보완)",
    "Part 3. 1등급 회수의 사각지대 (추적성 · 제품 조회)",
])

# ==================== PART 1: Q1 & Q2 직접 해답 (Seaborn + Matplotlib) ====================
with tab1:
    st.caption(f"현재 적용된 필터: {year_range[0]}-{year_range[1]}년 / 좌측 전체 필터 연동")
    st.subheader("Q1. 식품 유형마다 자주 발생하는 회수 원인이 다른가?")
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

        fig_hm, ax_hm = plt.subplots(figsize=(11, 4.7))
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
    st.subheader("Q2. 실제로 위생 불량이 가장 위험한 1등급 회수의 주요 사유일까?")
    c1, c2 = st.columns([1.15, 1])

    with c1:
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
            ax_g.set_title("회수 등급별 사유 비중 (%)", fontsize=11.5, fontweight="bold", pad=10)
            ax_g.spines["top"].set_visible(False)
            ax_g.spines["right"].set_visible(False)
            ax_g.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8.5)
            fig_g.tight_layout()
            st.pyplot(fig_g)
            plt.close(fig_g)
        else:
            st.info("1-3등급 데이터가 필터에 포함되어 있지 않습니다.")

    with c2:
        if not df_g1_all.empty:
            g1_cnt = df_g1_all["REASON_CAT"].value_counts()
            fig_g1, ax_g1 = plt.subplots(figsize=(6.6, 4.2))
            bars = ax_g1.barh(g1_cnt.index[::-1], g1_cnt.values[::-1], color="#C95A5A", height=0.6)
            for bar, v in zip(bars, g1_cnt.values[::-1]):
                pct = v / len(df_g1_all) * 100
                ax_g1.text(v + max(g1_cnt.values) * 0.02, bar.get_y() + bar.get_height() / 2, f"{v}건 ({pct:.1f}%)", va="center", fontsize=9.5, fontweight="bold")
            ax_g1.set_xlim(0, g1_cnt.max() * 1.32)
            ax_g1.set_xlabel("1등급 회수 건수 (건)", fontsize=10)
            ax_g1.set_title(f"1등급(최고위해) 회수 원인 순위 (총 {len(df_g1_all)}건)", fontsize=11.5, fontweight="bold", pad=10)
            ax_g1.spines["top"].set_visible(False)
            ax_g1.spines["right"].set_visible(False)
            fig_g1.tight_layout()
            st.pyplot(fig_g1)
            plt.close(fig_g1)
        else:
            st.info("현재 필터에 1등급 데이터가 없습니다.")

    g1_micro_pct = (df_g1_all["REASON_CAT"] == "미생물·식중독균").mean() * 100 if g1_n > 0 else 0.0
    g1_foreign_pct = (df_g1_all["REASON_CAT"] == "이물 혼입").mean() * 100 if g1_n > 0 else 0.0
    st.info(
        f"Part 1 결론 ({year_range[0]}년부터 {year_range[1]}년까지의 지표 기준): "
        f"농산물(잔류농약), 축산물(미생물), 건강기능식품(품질·함량), 주류 및 용기(화학적 위해) 등 "
        f"식품 유형마다 주로 발생하는 회수 원인이 뚜렷하게 다릅니다. "
        f"또한 해당 기간 1등급({g1_n}건)의 최다 원인은 {g1_top_reason}({g1_top_cnt}건, {g1_top_pct:.1f}%)이며, "
        f"뉴스에 자주 나오는 미생물({g1_micro_pct:.1f}%)과 이물 혼입({g1_foreign_pct:.1f}%)은 주로 2-3등급에 집중되어 있습니다."
    )

# ==================== PART 2: 기간 편중 검증 & 반전 ====================
with tab2:
    st.caption("현재 적용된 필터: 연도 고정(2013-2026년 전체 비교) / 좌측 회수 등급·식품 유형·위해 사유 필터 연동")
    st.subheader("Part 1의 결론은 기간 편중 앞에서도 그대로일까?")

    if not df_all_years.empty:
        t2_left, t2_right = st.columns([1.05, 1])

        with t2_left:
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
            ax_yr.set_title(f"연도별 회수·판매중지 공고 건수 (총 {total_yr:,}건)", fontsize=11.5, fontweight="bold", pad=10)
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
            p_cnt = pd.crosstab(df_all_years["REASON_CAT"], df_all_years["PERIOD_GROUP"])
            p_pct = pd.crosstab(df_all_years["REASON_CAT"], df_all_years["PERIOD_GROUP"], normalize="columns") * 100
            periods = [p for p in ["과거 (2013-2024)", "최근 2년 (2025-2026)"] if p in p_pct.columns]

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
                        "과거 (2013-2024)": "#B0B8C1",
                        "최근 2년 (2025-2026)": "#D9534F",
                    },
                    title="과거(2013-2024) vs 최근 2년(2025-2026) 사유 비중 대조",
                )
                fig_comp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_comp.update_layout(
                    height=410,
                    xaxis_title="",
                    yaxis=dict(title="기간 내 비중 (%)", range=[0, comp_df["비중(%)"].max() * 1.25]),
                    xaxis=dict(tickangle=-25),
                    legend=dict(orientation="h", y=1.08, xanchor="right", x=1, title=""),
                    margin=dict(l=10, r=10, t=50, b=10),
                )
                st.plotly_chart(fig_comp, use_container_width=True)

        rec_df = df_all_years[df_all_years["YEAR"] >= 2025]
        past_df = df_all_years[df_all_years["YEAR"] < 2025]
        rec_share = len(rec_df) / len(df_all_years) * 100
        rec_micro_pct = (rec_df["REASON_CAT"] == "미생물·식중독균").mean() * 100 if len(rec_df) else 0.0
        rec_for_pct = (rec_df["REASON_CAT"] == "이물 혼입").mean() * 100 if len(rec_df) else 0.0
        past_ill_pct = (past_df["REASON_CAT"] == "무등록·불법원료").mean() * 100 if len(past_df) else 0.0

        st.success(
            f"Part 2 결론 (2013년부터 2026년까지의 전체 지표 기준): "
            f"전체 공고의 {rec_share:.1f}%({len(rec_df)}건)가 최근 2년(2025-2026년)에 집중되어 있습니다. "
            f"과거(2013-2024년)에는 무등록·불법원료({past_ill_pct:.1f}%) 비중이 가장 컸지만, "
            f"최근 2년만 보면 미생물({rec_micro_pct:.1f}%)과 이물 혼입({rec_for_pct:.1f}%)이 합계 {rec_micro_pct + rec_for_pct:.1f}%로 크게 늘었습니다. "
            f"단기적으로 자주 발생하는 위생·이물 관리에 집중하는 동시에, 장기적으로 1등급 위해를 일으키는 무허가 제조를 막는 제도적 보완이 함께 이루어져야 합니다."
        )

    with st.expander(f"비정형 서술형 회수사유 원문 예시 보기 (총 {df_raw['RTRVLPRVNS'].nunique()}종 -> 7개 범주 정제)"):
        st.caption("원본 RTRVLPRVNS 컬럼은 표준 코드가 아닌 서술형 텍스트로 기록되어 있어 키워드 기반 범주화가 필요했습니다.")
        sample_raw = (
            df_raw[["PRDTNM", "RTRVLPRVNS", "REASON_CAT", "GRADE_CLEAN"]]
            .drop_duplicates(subset=["RTRVLPRVNS"])
            .head(10)
            .rename(columns={"PRDTNM": "제품명", "RTRVLPRVNS": "원본 서술형 사유", "REASON_CAT": "정제 범주", "GRADE_CLEAN": "등급"})
        )
        st.dataframe(sample_raw, use_container_width=True, hide_index=True)

# ==================== PART 3: 1등급 사후 회수의 사각지대 & 제품 조회 ====================
with tab3:
    st.caption(f"현재 적용된 필터: {year_range[0]}-{year_range[1]}년 / 좌측 전체 필터 연동")
    st.subheader("왜 1등급(무허가 제조)은 사후 회수보다 사전 차단 규제가 필수적인가?")

    p3_left, p3_right = st.columns([1.15, 1])

    with p3_left:
        sub_g = df[df["GRADE_CLEAN"].isin(["1등급", "2등급", "3등급"])]
        t_rows = []
        for g in ["1등급", "2등급", "3등급"]:
            sg = sub_g[sub_g["GRADE_CLEAN"] == g]
            if not sg.empty:
                for label, col_name in [
                    ("인허가번호", "HAS_LCNS"),
                    ("품목보고번호", "HAS_REPORT"),
                    ("바코드(POS)", "HAS_BRCD"),
                    ("3종 모두 보유", "HAS_ALL_3"),
                ]:
                    t_rows.append({
                        "회수등급": g,
                        "추적 식별 항목": label,
                        "보유율(%)": round(sg[col_name].mean() * 100, 1),
                        "보유건수": int(sg[col_name].sum()),
                        "전체건수": len(sg),
                    })

        if t_rows:
            t_df = pd.DataFrame(t_rows)
            fig_trace = px.bar(
                t_df,
                x="추적 식별 항목",
                y="보유율(%)",
                color="회수등급",
                barmode="group",
                text="보유율(%)",
                hover_data={"보유건수": True, "전체건수": True, "보유율(%)": ":.1f"},
                color_discrete_map={"1등급": "#D94848", "2등급": "#F28E2B", "3등급": "#4E79A7"},
                category_orders={"회수등급": ["1등급", "2등급", "3등급"]},
                title="1) 회수 등급별 추적·식별 정보 보유율 비교 (%)",
            )
            fig_trace.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_trace.update_layout(
                height=390,
                xaxis_title="",
                yaxis=dict(title="보유율 (%)", range=[0, 112]),
                legend=dict(orientation="h", y=1.08, xanchor="right", x=1, title=""),
                margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(fig_trace, use_container_width=True)
        else:
            st.info("1-3등급 데이터가 필터에 포함되어 있지 않습니다.")

    with p3_right:
        comp_counts = df["BSSHNM"].value_counts()
        df_c = df.copy()
        df_c["COMP_CNT"] = df_c["BSSHNM"].map(comp_counts)
        df_c["적발규모"] = pd.cut(
            df_c["COMP_CNT"],
            bins=[0, 1, 2, 10000],
            labels=["1건 적발 업체", "2건 적발 업체", "3건 이상 다량 적발 업체"],
        )
        b_df = (
            df_c.groupby("적발규모", observed=False)
            .agg(
                업체수=("BSSHNM", "nunique"),
                총회수건수=("PRDTNM", "count"),
                일등급건수=("GRADE_CLEAN", lambda s: int((s == "1등급").sum())),
            )
            .reset_index()
        )
        b_df = b_df[b_df["총회수건수"] > 0].copy()

        if not b_df.empty:
            b_df["1등급 비중(%)"] = (b_df["일등급건수"] / b_df["총회수건수"] * 100).round(1)
            b_df["전체 1등급 점유율(%)"] = (
                (b_df["일등급건수"] / g1_n * 100).round(1) if g1_n > 0 else 0.0
            )
            b_df["라벨"] = b_df.apply(lambda r: f"{r['1등급 비중(%)']:.1f}%<br>({r['일등급건수']}/{r['총회수건수']}건)", axis=1)

            fig_bucket = px.bar(
                b_df,
                x="적발규모",
                y="1등급 비중(%)",
                text="라벨",
                color="1등급 비중(%)",
                color_continuous_scale="Reds",
                range_color=[0, 100],
                hover_data={"업체수": True, "총회수건수": True, "일등급건수": True, "전체 1등급 점유율(%)": ":.1f"},
                title="2) 업체 적발 규모별 1등급 비중 (%)",
            )
            fig_bucket.update_traces(textposition="outside")
            fig_bucket.update_layout(
                height=390,
                xaxis_title="",
                yaxis=dict(title="해당 그룹 내 1등급 비중 (%)", range=[0, 108]),
                coloraxis_showscale=False,
                margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(fig_bucket, use_container_width=True)

    g1_all3_pct = df_g1_all["HAS_ALL_3"].mean() * 100 if g1_n > 0 else 0.0
    g3_sub = df[df["GRADE_CLEAN"] == "3등급"]
    g3_all3_pct = g3_sub["HAS_ALL_3"].mean() * 100 if len(g3_sub) > 0 else 0.0
    multi_row = b_df[b_df["적발규모"] == "3건 이상 다량 적발 업체"]
    if not multi_row.empty and g1_n > 0:
        m_comps = int(multi_row["업체수"].iloc[0])
        m_g1_share = float(multi_row["전체 1등급 점유율(%)"].iloc[0])
        m_g1_rate = float(multi_row["1등급 비중(%)"].iloc[0])
        multi_msg = f"또한 3건 이상 다량 적발된 소수 {m_comps}개 업체가 전체 1등급의 {m_g1_share:.1f}%를 차지하며, 이들의 1등급 비중은 {m_g1_rate:.1f}%에 달합니다. "
    else:
        multi_msg = ""

    st.warning(
        f"Part 3 결론 ({year_range[0]}년부터 {year_range[1]}년까지의 지표 기준): "
        f"가장 위험한 1등급일수록 인허가번호, 품목보고번호, 바코드 3종을 모두 갖춘 비율이 "
        f"{g1_all3_pct:.1f}%(3등급 {g3_all3_pct:.1f}%)로 낮아 유통망 POS 차단이나 사후 추적이 어렵습니다. "
        f"{multi_msg}따라서 사후 회수에만 의존하기보다 무허가 제조를 사전에 차단하는 규제와 점검 체계가 필요합니다."
    )

    st.divider()
    st.subheader("회수 제품 실시간 검색 및 원문 · 이미지 확인")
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

    st.caption(f"검색 결과: {len(df_search):,}건")

    display_cols = {
        "CRET_DTM": "등록일시",
        "GRADE_CLEAN": "등급",
        "PRDLST_TYPE_CLEAN": "식품유형",
        "PRDLST_CD_NM": "세부품목",
        "PRDTNM": "제품명",
        "REASON_CAT": "분류범주",
        "RTRVLPRVNS": "회수사유 원문",
        "BSSHNM": "업체명",
        "LCNS_STATUS": "인허가",
    }
    table_df = df_search[list(display_cols.keys())].rename(columns=display_cols).copy()
    table_df["등록일시"] = table_df["등록일시"].astype(str).str.slice(0, 10)

    st.dataframe(table_df, use_container_width=True, height=300, hide_index=True)

    csv_bytes = table_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("검색 결과 CSV 다운로드", data=csv_bytes, file_name="filtered_I0490_recall.csv", mime="text/csv")

    if not df_search.empty:
        with st.expander("개별 회수 제품 상세 정보 및 식약처 제품 이미지 보기"):
            selected_idx = st.selectbox(
                "제품 선택",
                options=df_search.index.tolist(),
                format_func=lambda idx: f"[{df_search.loc[idx, 'GRADE_CLEAN']}] {df_search.loc[idx, 'PRDTNM']} - {df_search.loc[idx, 'BSSHNM']} ({str(df_search.loc[idx, 'CRET_DTM'])[:10]})",
            )
            row = df_search.loc[selected_idx]
            d1, d2 = st.columns([1.6, 1])
            with d1:
                st.write(f"제품명: {row['PRDTNM']} ({row['PRDLST_CD_NM']} / {row['PRDLST_TYPE_CLEAN']})")
                st.write(f"회수 등급 / 범주: {row['GRADE_CLEAN']} / {row['REASON_CAT']}")
                st.write(f"회수 사유 원문: {row['RTRVLPRVNS']}")
                st.write(f"업체명 / 소재지: {row['BSSHNM']} ({row['ADDR']})")
                st.write(f"추적 식별 정보: 인허가 {row['LCNS_STATUS']} / 품목보고 {'보유' if row['HAS_REPORT'] else '미보유'} / 바코드 {'보유' if row['HAS_BRCD'] else '미보유'}")
                st.write(f"소비기한 / 회수 방법: {row['DISTBTMLMT']} / {row['RTRVLPLANDOC_RTRVLMTHD']}")
            with d2:
                if row["FIRST_IMG"]:
                    try:
                        st.image(row["FIRST_IMG"], caption="식약처 등록 제품 이미지", use_container_width=True)
                    except Exception:
                        st.info("이미지를 직접 표시하지 못했습니다.")
                    st.link_button("식약처 원본 이미지 열기", row["FIRST_IMG"])
                else:
                    st.info("등록된 제품 이미지가 없습니다.")

# ---------- 5. 최종 결론 및 데이터의 한계 (모든 탭 하단에 나란히 고정 표시) ----------
st.divider()
col_final, col_limit = st.columns([1.35, 1])

with col_final:
    st.subheader("최종 결론 (2013-2026년 전체 기준)")
    st.success(
        "식품 유형마다 주로 발생하는 회수 원인이 다르며(농산물 잔류농약, 축산물 미생물, 건강기능식품 품질·함량 등), "
        "가장 치명적인 1등급 회수(133건)의 절반 이상(52.6%)은 위생 불량이 아닌 무등록·불법원료에서 비롯됩니다. "
        "다만 최근 2년(2025-2026년)에는 미생물과 이물 혼입이 42.0%로 크게 늘었으므로, "
        "위생·이물 관리 강화와 함께 사후 추적이 어려운 무허가 제조를 사전에 차단하는 규제가 병행되어야 합니다."
    )

with col_limit:
    st.subheader("데이터의 한계")
    st.info(
        "1. 기간 편중: 전체 389건 중 72.2%(281건)가 2025-2026년(2026년 11월 20일까지)에 집중되어 장기 추세 해석에 유의해야 합니다.\n\n"
        "2. 비정형 서술 사유: 회수 사유가 161종 자유 텍스트로 기록되어 키워드 규칙으로 7개 범주(커버율 99.7%)로 정제했습니다.\n\n"
        "3. 일괄 적발 및 미등록 특성: 다량 적발 건수에는 동일 업체 1일 일괄 단속 사례가 포함되며, 농산물 등은 품목보고번호·바코드 대상이 아닐 수 있습니다."
    )
