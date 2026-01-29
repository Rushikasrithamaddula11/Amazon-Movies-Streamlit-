import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Prime Video Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- ENHANCED CSS ----------------
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #0F171E;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #1B2530;
    }
    ::-webkit-scrollbar-thumb {
        background: #00A8E1;
        border-radius: 4px;
    }
    
    /* Hero header */
    .hero {
        padding: 40px 30px;
        background: linear-gradient(135deg, #0F171E 0%, #1B2530 50%, #0F171E 100%);
        border-radius: 20px;
        margin-bottom: 30px;
        border: 1px solid rgba(0, 168, 225, 0.2);
        box-shadow: 0 8px 32px rgba(0, 168, 225, 0.1);
    }
    
    .hero h1 {
        color: #00A8E1;
        font-size: 48px;
        font-weight: 800;
        margin-bottom: 10px;
        text-shadow: 0 0 20px rgba(0, 168, 225, 0.3);
    }
    
    .hero p {
        color: #B0BEC5;
        font-size: 18px;
        margin: 0;
    }
    
    /* Stats cards */
    .stat-card {
        background: linear-gradient(135deg, #1B2530 0%, #243442 100%);
        padding: 30px;
        border-radius: 16px;
        border: 1px solid rgba(0, 168, 225, 0.15);
        transition: all 0.3s ease;
        height: 100%;
        text-align: center;
    }
    
    .stat-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 35px rgba(0, 168, 225, 0.25);
        border-color: rgba(0, 168, 225, 0.4);
    }
    
    .stat-value {
        color: #00A8E1;
        font-size: 48px;
        font-weight: 800;
        margin: 15px 0;
        text-shadow: 0 0 10px rgba(0, 168, 225, 0.3);
    }
    
    .stat-label {
        color: #8197A4;
        font-size: 14px;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }
    
    .stat-icon {
        font-size: 40px;
        margin-bottom: 10px;
    }
    
    .stat-subtitle {
        color: #B0BEC5;
        font-size: 12px;
        margin-top: 10px;
    }
    
    /* Section headers */
    .section-header {
        color: #00A8E1;
        font-size: 28px;
        font-weight: 700;
        margin: 40px 0 20px 0;
        padding-bottom: 10px;
        border-bottom: 2px solid rgba(0, 168, 225, 0.3);
    }
    
    /* Insight cards */
    .insight-card {
        background: linear-gradient(135deg, #1B2530 0%, #243442 100%);
        padding: 25px;
        border-radius: 16px;
        border-left: 4px solid #00A8E1;
        margin-bottom: 20px;
        transition: all 0.3s ease;
    }
    
    .insight-card:hover {
        transform: translateX(5px);
        box-shadow: 0 8px 25px rgba(0, 168, 225, 0.2);
    }
    
    .insight-title {
        color: #00A8E1;
        font-size: 18px;
        font-weight: 700;
        margin-bottom: 10px;
    }
    
    .insight-text {
        color: #B0BEC5;
        font-size: 14px;
        line-height: 1.6;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #1B2530;
        border-right: 1px solid rgba(0, 168, 225, 0.2);
    }
    
    section[data-testid="stSidebar"] > div {
        background-color: #1B2530;
    }
    
    /* Input fields */
    .stTextInput input {
        background-color: #243442;
        color: white;
        border: 1px solid rgba(0, 168, 225, 0.3);
        border-radius: 8px;
    }
    
    .stTextInput input:focus {
        border-color: #00A8E1;
        box-shadow: 0 0 0 1px #00A8E1;
    }
    
    .stSelectbox select {
        background-color: #243442;
        color: white;
        border: 1px solid rgba(0, 168, 225, 0.3);
        border-radius: 8px;
    }
    
    /* Slider */
    .stSlider > div > div > div {
        background-color: #00A8E1;
    }
    
    /* Data table */
    .dataframe {
        background-color: #1B2530 !important;
        color: white !important;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        color: #8197A4;
        padding: 30px;
        margin-top: 50px;
        border-top: 1px solid rgba(0, 168, 225, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("amazon_prime_titles.csv")
        df = df[df["type"] == "Movie"]
        df.fillna("", inplace=True)
        return df
    except FileNotFoundError:
        st.error("⚠️ Dataset not found. Please upload 'amazon_prime_titles.csv'")
        return pd.DataFrame()

df = load_data()

if df.empty:
    st.stop()

# ---------------- SIDEBAR FILTERS ----------------
with st.sidebar:
    st.markdown("<h2 style='color:#00A8E1; text-align:center;'>🎯 Filters</h2>", unsafe_allow_html=True)
    st.markdown("<hr style='border-color:rgba(0,168,225,0.3);'>", unsafe_allow_html=True)
    
    # Year range filter
    st.markdown("### 📅 Release Year")
    year_range = st.slider(
        "Select range",
        int(df.release_year.min()),
        int(df.release_year.max()),
        (2000, int(df.release_year.max())),
        label_visibility="collapsed"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Rating filter
    st.markdown("### ⭐ Rating")
    ratings = ["All"] + sorted(df.rating.unique().tolist())
    selected_rating = st.selectbox(
        "Select rating",
        ratings,
        label_visibility="collapsed"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Genre filter
    st.markdown("### 🎭 Genre")
    all_genres = set()
    for genres in df.listed_in.dropna():
        all_genres.update([g.strip() for g in genres.split(",")])
    genre_list = ["All"] + sorted(list(all_genres))
    selected_genre = st.selectbox(
        "Select genre",
        genre_list,
        label_visibility="collapsed"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Country filter
    st.markdown("### 🌍 Country")
    all_countries = set()
    for countries in df.country.dropna():
        all_countries.update([c.strip() for c in countries.split(",")])
    country_list = ["All"] + sorted(list(all_countries))[:50]  # Limit to top 50
    selected_country = st.selectbox(
        "Select country",
        country_list,
        label_visibility="collapsed"
    )

# Apply filters
filtered_df = df[df.release_year.between(year_range[0], year_range[1])]

if selected_rating != "All":
    filtered_df = filtered_df[filtered_df.rating == selected_rating]

if selected_genre != "All":
    filtered_df = filtered_df[filtered_df.listed_in.str.contains(selected_genre, case=False, na=False)]

if selected_country != "All":
    filtered_df = filtered_df[filtered_df.country.str.contains(selected_country, case=False, na=False)]

# ---------------- HERO HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>📊 Prime Video Analytics Dashboard</h1>
    <p>Comprehensive data insights and visualizations for Amazon Prime Video movie catalog</p>
</div>
""", unsafe_allow_html=True)

# ---------------- KEY METRICS ----------------
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    total_movies = len(filtered_df)
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">🎬</div>
        <div class="stat-value">{total_movies:,}</div>
        <div class="stat-label">Total Movies</div>
        <div class="stat-subtitle">In current selection</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    avg_year = int(filtered_df.release_year.mean()) if len(filtered_df) > 0 else 0
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">📅</div>
        <div class="stat-value">{avg_year}</div>
        <div class="stat-label">Avg Release Year</div>
        <div class="stat-subtitle">Mean of dataset</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    unique_ratings = filtered_df.rating.nunique()
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">⭐</div>
        <div class="stat-value">{unique_ratings}</div>
        <div class="stat-label">Rating Types</div>
        <div class="stat-subtitle">Unique categories</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    total_genres = len(set([g.strip() for genres in filtered_df.listed_in.dropna() for g in genres.split(",")]))
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">🎭</div>
        <div class="stat-value">{total_genres}</div>
        <div class="stat-label">Genres</div>
        <div class="stat-subtitle">Unique categories</div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    total_countries = len(set([c.strip() for countries in filtered_df.country.dropna() for c in countries.split(",")]))
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">🌍</div>
        <div class="stat-value">{total_countries}</div>
        <div class="stat-label">Countries</div>
        <div class="stat-subtitle">Production origins</div>
    </div>
    """, unsafe_allow_html=True)

# ---------------- PRIMARY CHARTS ----------------
st.markdown("<div class='section-header'>📈 Temporal Trends</div>", unsafe_allow_html=True)

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    # Movies over time - Enhanced
    year_counts = filtered_df.release_year.value_counts().sort_index().reset_index()
    year_counts.columns = ["Year", "Count"]
    
    fig1 = go.Figure()
    
    # Add area chart
    fig1.add_trace(go.Scatter(
        x=year_counts["Year"],
        y=year_counts["Count"],
        fill='tozeroy',
        fillcolor='rgba(0, 168, 225, 0.3)',
        line=dict(color='#00A8E1', width=3),
        mode='lines',
        name='Movies Released',
        hovertemplate='<b>%{x}</b><br>Movies: %{y}<extra></extra>'
    ))
    
    fig1.update_layout(
        title="Movies Released Over Time",
        title_font=dict(color='#00A8E1', size=20),
        plot_bgcolor="#0F171E",
        paper_bgcolor="#1B2530",
        font=dict(color="white"),
        xaxis=dict(gridcolor='rgba(0, 168, 225, 0.1)', title="Year"),
        yaxis=dict(gridcolor='rgba(0, 168, 225, 0.1)', title="Number of Movies"),
        hovermode='x unified',
        margin=dict(t=50, b=40, l=40, r=20),
        height=400
    )
    
    st.plotly_chart(fig1, use_container_width=True)

with chart_col2:
    # Cumulative movies over time
    year_counts['Cumulative'] = year_counts['Count'].cumsum()
    
    fig2 = go.Figure()
    
    fig2.add_trace(go.Scatter(
        x=year_counts["Year"],
        y=year_counts["Cumulative"],
        fill='tozeroy',
        fillcolor='rgba(30, 201, 255, 0.3)',
        line=dict(color='#1EC9FF', width=3),
        mode='lines',
        name='Cumulative Movies',
        hovertemplate='<b>%{x}</b><br>Total: %{y}<extra></extra>'
    ))
    
    fig2.update_layout(
        title="Cumulative Movies Added",
        title_font=dict(color='#00A8E1', size=20),
        plot_bgcolor="#0F171E",
        paper_bgcolor="#1B2530",
        font=dict(color="white"),
        xaxis=dict(gridcolor='rgba(0, 168, 225, 0.1)', title="Year"),
        yaxis=dict(gridcolor='rgba(0, 168, 225, 0.1)', title="Cumulative Count"),
        hovermode='x unified',
        margin=dict(t=50, b=40, l=40, r=20),
        height=400
    )
    
    st.plotly_chart(fig2, use_container_width=True)

# ---------------- DISTRIBUTION CHARTS ----------------
st.markdown("<div class='section-header'>📊 Distribution Analysis</div>", unsafe_allow_html=True)

dist_col1, dist_col2 = st.columns(2)

with dist_col1:
    # Ratings distribution - Donut chart
    rating_counts = filtered_df.rating.value_counts().head(10).reset_index()
    rating_counts.columns = ["Rating", "Count"]
    
    fig3 = go.Figure()
    fig3.add_trace(go.Pie(
        labels=rating_counts["Rating"],
        values=rating_counts["Count"],
        hole=0.5,
        marker=dict(
            colors=px.colors.sequential.Teal,
            line=dict(color='#0F171E', width=2)
        ),
        hovertemplate='<b>%{label}</b><br>%{value} movies<br>%{percent}<extra></extra>',
        textposition='auto',
        textinfo='label+percent'
    ))
    
    fig3.update_layout(
        title="Content Ratings Distribution",
        title_font=dict(color='#00A8E1', size=20),
        plot_bgcolor="#0F171E",
        paper_bgcolor="#1B2530",
        font=dict(color="white"),
        showlegend=True,
        margin=dict(t=50, b=40, l=20, r=20),
        height=400
    )
    
    st.plotly_chart(fig3, use_container_width=True)

with dist_col2:
    # Top countries
    country_count = {}
    for countries in filtered_df.country.dropna():
        for country in countries.split(","):
            country = country.strip()
            if country:
                country_count[country] = country_count.get(country, 0) + 1
    
    top_countries = sorted(country_count.items(), key=lambda x: x[1], reverse=True)[:10]
    country_df = pd.DataFrame(top_countries, columns=["Country", "Count"])
    
    fig4 = go.Figure()
    fig4.add_trace(go.Bar(
        x=country_df["Count"],
        y=country_df["Country"],
        orientation='h',
        marker=dict(
            color=country_df["Count"],
            colorscale=[[0, '#00A8E1'], [1, '#1EC9FF']],
            line=dict(color='rgba(0, 168, 225, 0.3)', width=1)
        ),
        hovertemplate='<b>%{y}</b><br>Movies: %{x}<extra></extra>'
    ))
    
    fig4.update_layout(
        title="Top 10 Countries by Movie Production",
        title_font=dict(color='#00A8E1', size=20),
        plot_bgcolor="#0F171E",
        paper_bgcolor="#1B2530",
        font=dict(color="white"),
        xaxis=dict(gridcolor='rgba(0, 168, 225, 0.1)', title="Number of Movies"),
        yaxis=dict(gridcolor='rgba(0, 168, 225, 0.1)'),
        margin=dict(t=50, b=40, l=120, r=20),
        height=400
    )
    
    st.plotly_chart(fig4, use_container_width=True)

# ---------------- GENRE ANALYSIS ----------------
st.markdown("<div class='section-header'>🎭 Genre Analytics</div>", unsafe_allow_html=True)

genre_col1, genre_col2 = st.columns([2, 1])

with genre_col1:
    # Top genres
    genre_count = {}
    for genres in filtered_df.listed_in.dropna():
        for genre in genres.split(","):
            genre = genre.strip()
            if genre:
                genre_count[genre] = genre_count.get(genre, 0) + 1
    
    top_genres = sorted(genre_count.items(), key=lambda x: x[1], reverse=True)[:15]
    genre_df = pd.DataFrame(top_genres, columns=["Genre", "Count"])
    
    fig5 = go.Figure()
    fig5.add_trace(go.Bar(
        x=genre_df["Count"],
        y=genre_df["Genre"],
        orientation='h',
        marker=dict(
            color=genre_df["Count"],
            colorscale=[[0, '#00A8E1'], [0.5, '#1EC9FF'], [1, '#00D4FF']],
            line=dict(color='rgba(0, 168, 225, 0.3)', width=1)
        ),
        hovertemplate='<b>%{y}</b><br>Movies: %{x}<extra></extra>'
    ))
    
    fig5.update_layout(
        title="Top 15 Genres",
        title_font=dict(color='#00A8E1', size=20),
        plot_bgcolor="#0F171E",
        paper_bgcolor="#1B2530",
        font=dict(color="white"),
        xaxis=dict(gridcolor='rgba(0, 168, 225, 0.1)', title="Number of Movies"),
        yaxis=dict(gridcolor='rgba(0, 168, 225, 0.1)'),
        margin=dict(t=50, b=40, l=150, r=20),
        height=500
    )
    
    st.plotly_chart(fig5, use_container_width=True)

with genre_col1:
    # Genre trends over time
    st.markdown("#### Genre Trends Over Time")
    
    # Select top 5 genres for trend analysis
    top_5_genres = [g[0] for g in top_genres[:5]]
    
    genre_trends = []
    for year in sorted(filtered_df.release_year.unique())[-20:]:  # Last 20 years
        year_df = filtered_df[filtered_df.release_year == year]
        for genre in top_5_genres:
            count = sum(year_df.listed_in.str.contains(genre, case=False, na=False))
            genre_trends.append({"Year": year, "Genre": genre, "Count": count})
    
    trends_df = pd.DataFrame(genre_trends)
    
    fig6 = px.line(
        trends_df,
        x="Year",
        y="Count",
        color="Genre",
        markers=True,
        color_discrete_sequence=px.colors.sequential.Teal
    )
    
    fig6.update_layout(
        plot_bgcolor="#0F171E",
        paper_bgcolor="#1B2530",
        font=dict(color="white"),
        xaxis=dict(gridcolor='rgba(0, 168, 225, 0.1)'),
        yaxis=dict(gridcolor='rgba(0, 168, 225, 0.1)'),
        margin=dict(t=20, b=40, l=40, r=20),
        height=350,
        hovermode='x unified'
    )
    
    st.plotly_chart(fig6, use_container_width=True)

# ---------------- KEY INSIGHTS ----------------
st.markdown("<div class='section-header'>💡 Key Insights</div>", unsafe_allow_html=True)

insight_col1, insight_col2, insight_col3 = st.columns(3)

with insight_col1:
    most_common_rating = filtered_df.rating.mode()[0] if len(filtered_df) > 0 else "N/A"
    rating_percentage = (filtered_df.rating == most_common_rating).sum() / len(filtered_df) * 100 if len(filtered_df) > 0 else 0
    
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">🎯 Most Common Rating</div>
        <div class="insight-text">
            <strong>{most_common_rating}</strong> is the most common content rating, 
            representing <strong>{rating_percentage:.1f}%</strong> of all movies in the current selection.
        </div>
    </div>
    """, unsafe_allow_html=True)

with insight_col2:
    if len(top_genres) > 0:
        top_genre = top_genres[0][0]
        top_genre_count = top_genres[0][1]
        genre_percentage = (top_genre_count / len(filtered_df)) * 100 if len(filtered_df) > 0 else 0
        
        st.markdown(f"""
        <div class="insight-card">
            <div class="insight-title">🎬 Dominant Genre</div>
            <div class="insight-text">
                <strong>{top_genre}</strong> leads with <strong>{top_genre_count}</strong> movies 
                ({genre_percentage:.1f}% of catalog), showing strong viewer preference.
            </div>
        </div>
        """, unsafe_allow_html=True)

with insight_col3:
    recent_years = filtered_df[filtered_df.release_year >= 2020]
    recent_percentage = (len(recent_years) / len(filtered_df)) * 100 if len(filtered_df) > 0 else 0
    
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">📅 Recent Content</div>
        <div class="insight-text">
            <strong>{recent_percentage:.1f}%</strong> of movies were released after 2020, 
            with <strong>{len(recent_years)}</strong> titles from recent years.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ---------------- DATA TABLE ----------------
st.markdown("<div class='section-header'>📋 Data Explorer</div>", unsafe_allow_html=True)

# Display options
show_rows = st.slider("Number of rows to display", 10, 100, 25, 5)

# Select columns to display
display_df = filtered_df[['title', 'release_year', 'rating', 'duration', 'listed_in', 'country']].head(show_rows)
display_df = display_df.rename(columns={
    'title': 'Title',
    'release_year': 'Year',
    'rating': 'Rating',
    'duration': 'Duration',
    'listed_in': 'Genres',
    'country': 'Country'
})

st.dataframe(
    display_df,
    use_container_width=True,
    height=400
)

# Download option
csv = filtered_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="📥 Download Filtered Data as CSV",
    data=csv,
    file_name="prime_video_filtered_data.csv",
    mime="text/csv",
)

# ---------------- STATISTICS SUMMARY ----------------
st.markdown("<div class='section-header'>📊 Statistical Summary</div>", unsafe_allow_html=True)

stat_col1, stat_col2, stat_col3 = st.columns(3)

with stat_col1:
    st.markdown("""
    <div class="insight-card">
        <div class="insight-title">📈 Dataset Statistics</div>
        <div class="insight-text">
    """, unsafe_allow_html=True)
    
    st.write(f"**Total Movies:** {len(filtered_df):,}")
    st.write(f"**Year Range:** {int(filtered_df.release_year.min())} - {int(filtered_df.release_year.max())}")
    st.write(f"**Median Year:** {int(filtered_df.release_year.median())}")
    
    st.markdown("</div></div>", unsafe_allow_html=True)

with stat_col2:
    st.markdown("""
    <div class="insight-card">
        <div class="insight-title">🎭 Content Diversity</div>
        <div class="insight-text">
    """, unsafe_allow_html=True)
    
    st.write(f"**Unique Ratings:** {filtered_df.rating.nunique()}")
    st.write(f"**Unique Genres:** {total_genres}")
    st.write(f"**Unique Countries:** {total_countries}")
    
    st.markdown("</div></div>", unsafe_allow_html=True)

with stat_col3:
    st.markdown("""
    <div class="insight-card">
        <div class="insight-title">🌟 Top Performers</div>
        <div class="insight-text">
    """, unsafe_allow_html=True)
    
    if len(top_countries) > 0:
        st.write(f"**Top Country:** {top_countries[0][0]} ({top_countries[0][1]} movies)")
    if len(top_genres) > 0:
        st.write(f"**Top Genre:** {top_genres[0][0]} ({top_genres[0][1]} movies)")
    st.write(f"**Most Common Rating:** {most_common_rating}")
    
    st.markdown("</div></div>", unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    <p style="font-size: 14px; margin-bottom: 5px;">📊 Prime Video Analytics Dashboard</p>
    <p style="font-size: 12px; color: #5A6C7A;">Data-Driven Insights • Built with Streamlit & Plotly</p>
</div>
""", unsafe_allow_html=True)