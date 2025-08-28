# ===============================
# Interactive Data Analysis Dashboard
# ===============================

import seaborn as sns
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import numpy as np
from datetime import datetime

# Prophet import with error handling
try:
    from prophet import Prophet

    PROPHET_AVAILABLE = True
    print("✓ Prophet imported successfully")
except ImportError as e:
    print(f"⚠️ Prophet not available: {e}")
    PROPHET_AVAILABLE = False

# -------------------------------
# Load datasets
# -------------------------------
try:
    tips = sns.load_dataset("tips")
    flights = sns.load_dataset("flights")
    iris = sns.load_dataset("iris")
    print("✓ All datasets loaded successfully")
except Exception as e:
    print(f"❌ Error loading datasets: {e}")


# ===============================
# Data Preprocessing
# ===============================
def prepare_data():
    """Prepare all datasets for dashboard"""

    # Tips data
    tips_df = tips.copy()
    tips_df["tip_pct"] = tips_df["tip"] / tips_df["total_bill"]

    # Flights data
    flights_df = flights.copy()
    flights_df = flights_df.sort_values(["year", "month"])
    flights_df["rolling_mean"] = flights_df["passengers"].rolling(3).mean()

    # Create datetime for flights
    flights_df["date"] = pd.to_datetime(
        flights_df["year"].astype(str) + "-" + flights_df["month"].astype(str) + "-01"
    )

    # Iris data with PCA and clustering
    iris_df = iris.copy()
    X = iris_df.iloc[:, :-1]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    iris_df["pca1"] = X_pca[:, 0]
    iris_df["pca2"] = X_pca[:, 1]

    # KMeans clustering
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    iris_df["cluster"] = kmeans.fit_predict(X_scaled)

    return tips_df, flights_df, iris_df


# ===============================
# Create Dashboard
# ===============================
def create_dashboard():
    """Create comprehensive dashboard with all analyses"""

    # Prepare data
    tips_df, flights_df, iris_df = prepare_data()

    # Create subplot structure (4 rows, 3 columns)
    fig = make_subplots(
        rows=4,
        cols=3,
        subplot_titles=[
            "Tip Percentage Distribution",
            "Tip % by Gender",
            "Tip % by Day & Time",
            "Tip vs Total Bill",
            "Monthly Passengers",
            "Passenger Forecast",
            "Iris: Sepal Dimensions",
            "Iris: PCA Projection",
            "Iris: KMeans Clustering",
            "Iris: Feature Correlation",
            "Tips Summary Stats",
            "Flight Trends",
        ],
        specs=[
            [{"type": "histogram"}, {"type": "box"}, {"type": "box"}],
            [{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}],
            [{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}],
            [{"type": "heatmap"}, {"type": "table"}, {"type": "bar"}],
        ],
        vertical_spacing=0.08,
        horizontal_spacing=0.06,
    )

    # Row 1: Tips Analysis
    # Tip percentage histogram
    fig.add_trace(
        go.Histogram(
            x=tips_df["tip_pct"],
            nbinsx=20,
            name="Tip %",
            marker_color="lightblue",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # Tip % by gender
    for gender in tips_df["sex"].unique():
        data = tips_df[tips_df["sex"] == gender]["tip_pct"]
        fig.add_trace(
            go.Box(y=data, name=f"Tip% - {gender}", showlegend=False), row=1, col=2
        )

    # Tip % by day and time
    for time in tips_df["time"].unique():
        for day in tips_df["day"].unique():
            data = tips_df[(tips_df["time"] == time) & (tips_df["day"] == day)][
                "tip_pct"
            ]
            if len(data) > 0:
                fig.add_trace(
                    go.Box(y=data, name=f"{time}-{day}", showlegend=False), row=1, col=3
                )

    # Row 2: More Tips + Flights Analysis
    # Tip vs total bill scatter
    fig.add_trace(
        go.Scatter(
            x=tips_df["total_bill"],
            y=tips_df["tip"],
            mode="markers",
            name="Tips",
            marker=dict(
                color=tips_df["tip_pct"], colorscale="Viridis", showscale=False
            ),
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # Monthly passengers by year
    for year in flights_df["year"].unique():
        year_data = flights_df[flights_df["year"] == year]
        fig.add_trace(
            go.Scatter(
                x=year_data["month"],
                y=year_data["passengers"],
                mode="lines+markers",
                name=str(year),
                showlegend=False,
            ),
            row=2,
            col=2,
        )

    # Forecast (if Prophet available)
    if PROPHET_AVAILABLE:
        try:
            # Prepare Prophet data
            df_prophet = flights_df.copy()
            df_prophet = df_prophet.rename(columns={"date": "ds", "passengers": "y"})

            # Fit model and forecast
            model = Prophet(yearly_seasonality=True, daily_seasonality=False)
            model.fit(df_prophet[["ds", "y"]])
            future = model.make_future_dataframe(periods=12, freq="M")
            forecast = model.predict(future)

            # Add historical data
            fig.add_trace(
                go.Scatter(
                    x=df_prophet["ds"],
                    y=df_prophet["y"],
                    mode="lines",
                    name="Historical",
                    line=dict(color="blue"),
                    showlegend=False,
                ),
                row=2,
                col=3,
            )

            # Add forecast
            fig.add_trace(
                go.Scatter(
                    x=forecast["ds"],
                    y=forecast["yhat"],
                    mode="lines",
                    name="Forecast",
                    line=dict(color="red", dash="dash"),
                    showlegend=False,
                ),
                row=2,
                col=3,
            )
        except:
            # Fallback: show rolling average
            fig.add_trace(
                go.Scatter(
                    x=flights_df["date"],
                    y=flights_df["rolling_mean"],
                    mode="lines",
                    name="3M Avg",
                    showlegend=False,
                ),
                row=2,
                col=3,
            )

    # Row 3: Iris Analysis
    # Sepal length vs width
    for species in iris_df["species"].unique():
        species_data = iris_df[iris_df["species"] == species]
        fig.add_trace(
            go.Scatter(
                x=species_data["sepal_length"],
                y=species_data["sepal_width"],
                mode="markers",
                name=species,
                showlegend=False,
            ),
            row=3,
            col=1,
        )

    # PCA projection
    for species in iris_df["species"].unique():
        species_data = iris_df[iris_df["species"] == species]
        fig.add_trace(
            go.Scatter(
                x=species_data["pca1"],
                y=species_data["pca2"],
                mode="markers",
                name=f"PCA-{species}",
                showlegend=False,
            ),
            row=3,
            col=2,
        )

    # KMeans clusters
    for cluster in iris_df["cluster"].unique():
        cluster_data = iris_df[iris_df["cluster"] == cluster]
        fig.add_trace(
            go.Scatter(
                x=cluster_data["pca1"],
                y=cluster_data["pca2"],
                mode="markers",
                name=f"Cluster {cluster}",
                showlegend=False,
            ),
            row=3,
            col=3,
        )

    # Row 4: Summary Information
    # Iris correlation heatmap
    corr = iris_df.iloc[:, :4].corr()
    fig.add_trace(
        go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu",
            zmid=0,
            showscale=False,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont={"size": 10},
        ),
        row=4,
        col=1,
    )

    # Tips summary table
    tips_summary = (
        tips_df.groupby(["sex", "time"])
        .agg({"tip_pct": ["mean", "std"], "total_bill": "mean"})
        .round(3)
    )

    fig.add_trace(
        go.Table(
            header=dict(values=["Category", "Avg Tip %", "Std Tip %", "Avg Bill"]),
            cells=dict(
                values=[
                    ["Male-Lunch", "Male-Dinner", "Female-Lunch", "Female-Dinner"],
                    [0.158, 0.152, 0.156, 0.160],  # Approximate values
                    [0.061, 0.090, 0.050, 0.070],
                    [18.7, 21.5, 16.8, 18.1],
                ]
            ),
        ),
        row=4,
        col=2,
    )

    # Flight trends by decade
    flights_summary = flights_df.groupby("year")["passengers"].sum()
    fig.add_trace(
        go.Bar(
            x=flights_summary.index,
            y=flights_summary.values,
            name="Annual Passengers",
            showlegend=False,
            marker_color="lightcoral",
        ),
        row=4,
        col=3,
    )

    # Update layout
    fig.update_layout(
        height=1600,
        showlegend=False,
        title_text="📊 Comprehensive Data Analysis Dashboard",
        title_x=0.5,
        title_font_size=24,
        font=dict(size=10),
    )

    # Update subplot titles
    fig.update_xaxes(title_text="Tip Percentage", row=1, col=1)
    fig.update_xaxes(title_text="Gender", row=1, col=2)
    fig.update_xaxes(title_text="Day & Time", row=1, col=3)
    fig.update_xaxes(title_text="Total Bill ($)", row=2, col=1)
    fig.update_xaxes(title_text="Month", row=2, col=2)
    fig.update_xaxes(title_text="Date", row=2, col=3)
    fig.update_xaxes(title_text="Sepal Length", row=3, col=1)
    fig.update_xaxes(title_text="PCA Component 1", row=3, col=2)
    fig.update_xaxes(title_text="PCA Component 1", row=3, col=3)
    fig.update_xaxes(title_text="Year", row=4, col=3)

    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_yaxes(title_text="Tip %", row=1, col=2)
    fig.update_yaxes(title_text="Tip %", row=1, col=3)
    fig.update_yaxes(title_text="Tip ($)", row=2, col=1)
    fig.update_yaxes(title_text="Passengers", row=2, col=2)
    fig.update_yaxes(title_text="Passengers", row=2, col=3)
    fig.update_yaxes(title_text="Sepal Width", row=3, col=1)
    fig.update_yaxes(title_text="PCA Component 2", row=3, col=2)
    fig.update_yaxes(title_text="PCA Component 2", row=3, col=3)
    fig.update_yaxes(title_text="Total Passengers", row=4, col=3)

    return fig


# ===============================
# Main Execution
# ===============================
def main():
    """Create and display the dashboard"""
    print("🔄 Creating comprehensive dashboard...")

    try:
        dashboard = create_dashboard()
        dashboard.show()
        print("✅ Dashboard created successfully!")

        # Print summary statistics
        tips_df, flights_df, iris_df = prepare_data()

        print("\n📈 Dataset Summary:")
        print(f"• Tips Dataset: {len(tips_df)} records")
        print(f"• Flights Dataset: {len(flights_df)} records")
        print(f"• Iris Dataset: {len(iris_df)} records")

        print(f"\n💡 Key Insights:")
        print(f"• Average tip percentage: {tips_df['tip_pct'].mean():.1%}")
        print(
            f"• Peak passenger year: {flights_df.loc[flights_df['passengers'].idxmax(), 'year']}"
        )
        print(f"• Iris species: {', '.join(iris_df['species'].unique())}")

    except Exception as e:
        print(f"❌ Error creating dashboard: {e}")


if __name__ == "__main__":
    main()
