from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"


st.set_page_config(
    page_title="Amsterdam Airbnb Market Explorer",
    page_icon="",
    layout="wide",
)


st.markdown(
    """
    <style>
    .block-container {padding-top: 1.3rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background-color: #f7f9fb;
        border: 1px solid #e1e7ef;
        padding: 14px 16px;
        border-radius: 6px;
    }
    h1, h2, h3 {letter-spacing: 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


LISTING_COLUMNS = [
    "id",
    "name",
    "host_id",
    "host_is_superhost_bool",
    "neighbourhood_cleansed_clean",
    "room_type_clean",
    "property_type_clean",
    "latitude_clean",
    "longitude_clean",
    "price_clean",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "availability_rate",
    "number_of_reviews",
    "reviews_per_month",
    "review_frequency_per_month",
    "review_scores_rating",
    "calculated_host_listings_count",
    "host_portfolio_type",
]


@st.cache_data(show_spinner=False)
def load_listing_master():
    path = DATA_DIR / "listing_master.csv"
    if not path.exists():
        st.error(f"Missing file: {path}")
        st.stop()

    header = pd.read_csv(path, nrows=0).columns
    usecols = [col for col in LISTING_COLUMNS if col in header]
    df = pd.read_csv(path, usecols=usecols)

    for col in ["price_clean", "review_scores_rating", "availability_rate", "reviews_per_month", "review_frequency_per_month"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "host_is_superhost_bool" in df.columns:
        df["superhost_status"] = df["host_is_superhost_bool"].map({True: "superhost", False: "not superhost"})
        df["superhost_status"] = df["superhost_status"].fillna("unknown")
    else:
        df["superhost_status"] = "unknown"

    return df


@st.cache_data(show_spinner=False)
def read_report_csv(filename):
    path = REPORTS_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def money(value):
    if pd.isna(value):
        return "N/A"
    return f"{value:,.0f}"


def number(value):
    if pd.isna(value):
        return "N/A"
    return f"{value:,.0f}"


def pct(value):
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:.1f}%"


def bar_chart(df, x, y, title, xlabel="", ylabel="", color="#63b3a2", horizontal=False):
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    if horizontal:
        ax.barh(df[y], df[x], color=color)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.invert_yaxis()
    else:
        ax.bar(df[x], df[y], color=color)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35)
    ax.set_title(title)
    ax.grid(axis="x" if horizontal else "y", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)


def histogram(series, title, xlabel, color="#8fb6d8", bins=35):
    clean = series.dropna()
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.hist(clean, bins=bins, color=color, edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Listing count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)


def scatter(df, x, y, title, xlabel, ylabel, color="#4d7ea8"):
    plot_df = df[[x, y]].dropna()
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.scatter(plot_df[x], plot_df[y], s=14, alpha=0.25, color=color)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)


listings = load_listing_master()

st.title("Amsterdam Airbnb Market Explorer")
st.caption("Local Streamlit dashboard using the processed Amsterdam Airbnb analysis files.")

with st.sidebar:
    st.header("Filters")

    price_data = listings["price_clean"].dropna() if "price_clean" in listings.columns else pd.Series(dtype=float)
    min_price = int(price_data.quantile(0.01)) if not price_data.empty else 0
    max_price = int(price_data.quantile(0.99)) if not price_data.empty else 1000
    price_range = st.slider("Listing price range", min_price, max_price, (min_price, max_price))

    room_options = sorted(listings["room_type_clean"].dropna().unique()) if "room_type_clean" in listings.columns else []
    selected_rooms = st.multiselect("Room type", room_options, default=room_options)

    neighbourhood_options = sorted(listings["neighbourhood_cleansed_clean"].dropna().unique()) if "neighbourhood_cleansed_clean" in listings.columns else []
    selected_neighbourhoods = st.multiselect("Neighbourhood", neighbourhood_options, default=neighbourhood_options)

    property_options = sorted(listings["property_type_clean"].dropna().unique()) if "property_type_clean" in listings.columns else []
    selected_properties = st.multiselect("Property type", property_options, default=property_options)

    superhost_options = sorted(listings["superhost_status"].dropna().unique())
    selected_superhost = st.multiselect("Superhost status", superhost_options, default=superhost_options)


filtered = listings.copy()
if "price_clean" in filtered.columns:
    filtered = filtered[filtered["price_clean"].between(price_range[0], price_range[1], inclusive="both") | filtered["price_clean"].isna()]
if selected_rooms and "room_type_clean" in filtered.columns:
    filtered = filtered[filtered["room_type_clean"].isin(selected_rooms)]
if selected_neighbourhoods and "neighbourhood_cleansed_clean" in filtered.columns:
    filtered = filtered[filtered["neighbourhood_cleansed_clean"].isin(selected_neighbourhoods)]
if selected_properties and "property_type_clean" in filtered.columns:
    filtered = filtered[filtered["property_type_clean"].isin(selected_properties)]
if selected_superhost:
    filtered = filtered[filtered["superhost_status"].isin(selected_superhost)]


tabs = st.tabs(
    [
        "Overview",
        "Neighbourhood",
        "Pricing",
        "Reviews",
        "Host and Model",
        "AI Analyst",
    ]
)


with tabs[0]:
    st.subheader("Market Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Listings", number(len(filtered)))
    c2.metric("Median price", money(filtered["price_clean"].median()))
    c3.metric("Average rating", f"{filtered['review_scores_rating'].mean():.2f}" if "review_scores_rating" in filtered else "N/A")
    c4.metric("Average availability", pct(filtered["availability_rate"].mean()) if "availability_rate" in filtered else "N/A")
    c5.metric("Total reviews", number(filtered["number_of_reviews"].sum()) if "number_of_reviews" in filtered else "N/A")

    left, right = st.columns(2)
    with left:
        if "room_type_clean" in filtered.columns:
            room_counts = filtered["room_type_clean"].value_counts().reset_index()
            room_counts.columns = ["room_type", "listing_count"]
            bar_chart(room_counts, "room_type", "listing_count", "Listings by Room Type", "Room type", "Listing count")
    with right:
        if "price_clean" in filtered.columns:
            histogram(filtered["price_clean"], "Listing Price Distribution", "Listing price", bins=40)

    st.markdown(
        "**Business note:** This page gives the quick market picture. Use filters to compare a listing against the relevant segment instead of using one city-wide average."
    )


with tabs[1]:
    st.subheader("Neighbourhood Analysis")
    if "neighbourhood_cleansed_clean" in filtered.columns:
        neighbourhood_summary = (
            filtered.groupby("neighbourhood_cleansed_clean", dropna=False)
            .agg(
                listing_count=("id", "count"),
                median_price=("price_clean", "median"),
                avg_rating=("review_scores_rating", "mean"),
                avg_reviews=("number_of_reviews", "mean"),
                avg_availability=("availability_rate", "mean"),
            )
            .reset_index()
            .sort_values("listing_count", ascending=False)
        )

        left, right = st.columns(2)
        with left:
            top_supply = neighbourhood_summary.head(12)
            bar_chart(
                top_supply,
                "listing_count",
                "neighbourhood_cleansed_clean",
                "Top Neighbourhoods by Listing Count",
                "Listing count",
                "Neighbourhood",
                color="#6aaed6",
                horizontal=True,
            )
        with right:
            top_price = neighbourhood_summary.dropna(subset=["median_price"]).sort_values("median_price", ascending=False).head(12)
            bar_chart(
                top_price,
                "median_price",
                "neighbourhood_cleansed_clean",
                "Highest Median Price Neighbourhoods",
                "Median price",
                "Neighbourhood",
                color="#d98c71",
                horizontal=True,
            )

        st.dataframe(neighbourhood_summary.round(2), use_container_width=True, hide_index=True)

        map_df = filtered.dropna(subset=["latitude_clean", "longitude_clean"]).rename(
            columns={"latitude_clean": "lat", "longitude_clean": "lon"}
        )
        if not map_df.empty:
            st.map(map_df[["lat", "lon"]].sample(min(len(map_df), 3000), random_state=42))

    st.markdown(
        "**Business note:** Neighbourhood benchmarking matters because Amsterdam prices and supply are not evenly distributed across the city."
    )


with tabs[2]:
    st.subheader("Pricing Insights")
    left, right = st.columns(2)
    with left:
        if "room_type_clean" in filtered.columns:
            room_price = (
                filtered.groupby("room_type_clean")
                .agg(listing_count=("id", "count"), median_price=("price_clean", "median"))
                .reset_index()
                .sort_values("median_price", ascending=False)
            )
            bar_chart(room_price, "room_type_clean", "median_price", "Median Price by Room Type", "Room type", "Median price")
            st.dataframe(room_price.round(2), use_container_width=True, hide_index=True)
    with right:
        if "property_type_clean" in filtered.columns:
            property_price = (
                filtered.groupby("property_type_clean")
                .agg(listing_count=("id", "count"), median_price=("price_clean", "median"))
                .reset_index()
            )
            property_price = property_price[property_price["listing_count"] >= 20].sort_values("median_price", ascending=False).head(12)
            bar_chart(
                property_price,
                "median_price",
                "property_type_clean",
                "Top Property Types by Median Price",
                "Median price",
                "Property type",
                color="#8f9fca",
                horizontal=True,
            )
            st.dataframe(property_price.round(2), use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        if {"accommodates", "price_clean"}.issubset(filtered.columns):
            scatter(filtered, "accommodates", "price_clean", "Price vs Accommodates", "Accommodates", "Listing price")
    with right:
        if {"bedrooms", "price_clean"}.issubset(filtered.columns):
            scatter(filtered, "bedrooms", "price_clean", "Price vs Bedrooms", "Bedrooms", "Listing price", color="#7f9f7f")

    st.markdown(
        "**Business note:** Listing type, property type, and capacity explain much of the pricing story. Calendar-level prices are missing, so this dashboard does not show daily or weekend pricing."
    )


with tabs[3]:
    st.subheader("Review and Demand Signals")
    left, right = st.columns(2)
    with left:
        if "review_frequency_per_month" in filtered.columns:
            histogram(filtered["review_frequency_per_month"], "Review Frequency Distribution", "Review frequency per month", color="#f0b56f")
    with right:
        if "room_type_clean" in filtered.columns:
            freq_col = "review_frequency_per_month" if "review_frequency_per_month" in filtered.columns else "reviews_per_month"
            review_room = (
                filtered.groupby("room_type_clean")
                .agg(listing_count=("id", "count"), median_review_frequency=(freq_col, "median"), median_price=("price_clean", "median"))
                .reset_index()
                .sort_values("median_review_frequency", ascending=False)
            )
            bar_chart(
                review_room,
                "room_type_clean",
                "median_review_frequency",
                "Median Review Frequency by Room Type",
                "Room type",
                "Median review frequency",
                color="#d594bf",
            )
            st.dataframe(review_room.round(2), use_container_width=True, hide_index=True)

    score_summary = read_report_csv("4_5_score_dimension_summary.csv")
    if not score_summary.empty:
        st.markdown("**Review score sub-dimensions**")
        bar_chart(
            score_summary.sort_values("average_score", ascending=False),
            "score_dimension",
            "average_score",
            "Average Review Score Sub-Dimensions",
            "Score dimension",
            "Average score",
            color="#a6c96a",
        )
        st.dataframe(score_summary.round(3), use_container_width=True, hide_index=True)

    high_review = read_report_csv("4_5_high_review_low_score_summary.csv")
    if not high_review.empty:
        st.markdown("**High review count but lower score listing flag**")
        st.dataframe(high_review, use_container_width=True, hide_index=True)

    st.markdown(
        "**Business note:** Reviews are a demand proxy, not booking data. Review frequency is more useful than total reviews because it adjusts partly for listing activity over time."
    )


with tabs[4]:
    st.subheader("Host and Model View")
    host_summary = read_report_csv("4_4_host_segment_summary.csv")
    if not host_summary.empty:
        left, right = st.columns(2)
        with left:
            bar_chart(host_summary, "host_segment", "host_count", "Number of Hosts by Segment", "Host segment", "Host count")
        with right:
            bar_chart(host_summary, "host_segment", "total_listings", "Listings Controlled by Host Segment", "Host segment", "Total listings", color="#8f9fca")
        st.dataframe(host_summary.round(3), use_container_width=True, hide_index=True)

    model_comparison = read_report_csv("6_1_price_prediction_model_comparison.csv")
    if not model_comparison.empty:
        st.markdown("**Price prediction model comparison**")
        st.dataframe(model_comparison.round(3), use_container_width=True, hide_index=True)
        bar_chart(
            model_comparison.sort_values("mae_price"),
            "model",
            "mae_price",
            "Model MAE Price Comparison",
            "Model",
            "MAE price",
            color="#6fb18f",
        )

    error_segment = read_report_csv("6_1_best_model_error_by_price_segment.csv")
    if not error_segment.empty:
        st.markdown("**Best model error by price segment**")
        st.dataframe(error_segment.round(3), use_container_width=True, hide_index=True)

    st.markdown(
        "**Business note:** The model is useful for rough benchmarking, but premium listings still have larger errors and need human review."
    )


with tabs[5]:
    st.subheader("AI Analyst Prototype")
    validation = read_report_csv("7_8_ai_assistant_demo_validation_status.csv")
    retrieval_tests = read_report_csv("7_8_ai_assistant_retrieval_tests.csv")

    st.markdown(
        """
        The AI Analyst Assistant is a notebook-based RAG prototype. It retrieves evidence from project report files,
        builds a guarded prompt, and can call an LLM API if a valid provider key is available.
        """
    )

    if not validation.empty:
        st.markdown("**Prototype validation status**")
        st.dataframe(validation, use_container_width=True, hide_index=True)

    if not retrieval_tests.empty:
        st.markdown("**Retrieval test questions**")
        st.dataframe(retrieval_tests.round(3), use_container_width=True, hide_index=True)

    st.info(
        "Live LLM answering depends on a valid API key and provider quota. The dashboard documents the prototype and retrieval tests without storing any secret key."
    )

    st.markdown(
        "**Business note:** This is useful as a demo of how business users could ask questions from the analysis instead of reading every notebook manually."
    )

