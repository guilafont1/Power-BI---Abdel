from pathlib import Path
from typing import Iterable, Optional, Tuple
import os

import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dcc, html
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "csv"
ORDERS_FILE = DATA_DIR / "orders (1).csv"
ORDER_DETAILS_FILE = DATA_DIR / "order_details.csv"
PRODUCTS_FILE = DATA_DIR / "products.csv"
CUSTOMERS_FILE = DATA_DIR / "customers (1).csv"
CATEGORIES_FILE = DATA_DIR / "categories.csv"


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Charge les données sources en DataFrames pandas."""
    na_values = ["NULL"]
    orders = pd.read_csv(
        ORDERS_FILE,
        parse_dates=["orderDate", "requiredDate", "shippedDate"],
        na_values=na_values,
    )
    details = pd.read_csv(ORDER_DETAILS_FILE, na_values=na_values)
    products = pd.read_csv(PRODUCTS_FILE, na_values=na_values)
    customers = pd.read_csv(CUSTOMERS_FILE, na_values=na_values)
    categories = pd.read_csv(CATEGORIES_FILE, na_values=na_values)
    employees = pd.read_csv(DATA_DIR / "employees.csv", na_values=na_values)

    # Normalisation des noms de colonnes en minuscule pour aligner tout le pipeline
    orders.columns = orders.columns.str.lower()
    details.columns = details.columns.str.lower()
    products.columns = products.columns.str.lower()
    customers.columns = customers.columns.str.lower()
    categories.columns = categories.columns.str.lower()
    employees.columns = employees.columns.str.lower()
    return orders, details, products, customers, categories, employees


def build_fact_table(
    orders: pd.DataFrame,
    details: pd.DataFrame,
    products: pd.DataFrame,
    customers: pd.DataFrame,
    categories: pd.DataFrame,
    employees: pd.DataFrame,
) -> pd.DataFrame:
    """Construit la table de faits enrichie pour les KPIs et filtres."""
    orders_enriched = (
        orders.merge(
            customers[["customerid", "companyname", "country"]],
            on="customerid",
            how="left",
        )
        .merge(
            employees[["employeeid", "lastname", "firstname"]],
            on="employeeid",
            how="left",
        )
    )

    fact = (
        details.merge(
            orders_enriched[
                [
                    "orderid",
                    "orderdate",
                    "shippeddate",
                    "customerid",
                    "employeeid",
                    "lastname",
                    "firstname",
                    "companyname",
                    "country",
                ]
            ],
            on="orderid",
            how="left",
        )
        .merge(
            products[["productid", "productname", "categoryid"]],
            on="productid",
            how="left",
        )
        .merge(
            categories[["categoryid", "categoryname"]],
            on="categoryid",
            how="left",
        )
    )

    fact["employee_name"] = fact["firstname"].fillna("") + " " + fact["lastname"].fillna("")
    fact["employee_name"] = fact["employee_name"].str.strip()

    fact["gross_amount"] = fact["quantity"] * fact["unitprice"]
    fact["revenue"] = fact["gross_amount"] * (1 - fact["discount"])
    fact["ordermonth"] = fact["orderdate"].dt.to_period("M").dt.to_timestamp()
    # KPI bonus : délai de livraison en jours
    shipped_col = None
    for col in fact.columns:
        if col.lower().startswith("shippeddate"):
            shipped_col = col
            break
    if shipped_col is not None:
        fact["delivery_days"] = (fact[shipped_col] - fact["orderdate"]).dt.days
    else:
        fact["delivery_days"] = pd.NA
    return fact


def apply_filters(
    df: pd.DataFrame,
    date_range: Optional[Tuple[Optional[str], Optional[str]]],
    countries: Optional[Iterable[str]],
    categories: Optional[Iterable[int]],
) -> pd.DataFrame:
    """Applique les filtres globaux sur la table de faits."""
    filtered = df.copy()
    if date_range:
        start, end = date_range
        if start:
            filtered = filtered[filtered["orderdate"] >= pd.to_datetime(start)]
        if end:
            filtered = filtered[filtered["orderdate"] <= pd.to_datetime(end)]
    if countries:
        filtered = filtered[filtered["country"].isin(countries)]
    if categories:
        filtered = filtered[filtered["categoryid"].isin(categories)]
    return filtered


orders_df, details_df, products_df, customers_df, categories_df, employees_df = load_data()
fact_df = build_fact_table(orders_df, details_df, products_df, customers_df, categories_df, employees_df)

country_options = sorted(fact_df["country"].dropna().unique())
category_options = [
    {"label": row["categoryname"], "value": int(row["categoryid"])}
    for _, row in categories_df.sort_values("categoryname").iterrows()
]

app = Dash(__name__)

app.layout = html.Div(
    [
        html.Div(
            [
                html.Div(
                    [
                        html.Div("Northwind Analytics", className="header-title"),
                        html.Div(
                            "Vue globale des ventes, des clients et des produits",
                            className="header-subtitle",
                        ),
                        html.Div(
                            [
                                html.Span("Python · Dash", className="header-pill"),
                                html.Span(
                                    "Dataset Northwind", className="header-pill header-pill--soft"
                                ),
                            ],
                            className="header-tags",
                        ),
                    ],
                    className="header-content",
                ),
            ],
            className="header",
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.Div("Période", className="filter-label"),
                        dcc.DatePickerRange(
                            id="date-filter",
                            start_date=orders_df["orderdate"].min(),
                            end_date=orders_df["orderdate"].max(),
                            display_format="DD/MM/YYYY",
                            minimum_nights=0,
                            clearable=False,
                        ),
                    ],
                    className="filter-item",
                ),
                html.Div(
                    [
                        html.Div("Pays", className="filter-label"),
                        dcc.Dropdown(
                            id="country-filter",
                            options=[{"label": c, "value": c} for c in country_options],
                            multi=True,
                            placeholder="Filtrer par pays",
                        ),
                    ],
                    className="filter-item",
                ),
                html.Div(
                    [
                        html.Div("Catégorie", className="filter-label"),
                        dcc.Dropdown(
                            id="category-filter",
                            options=category_options,
                            multi=True,
                            placeholder="Filtrer par catégorie",
                        ),
                    ],
                    className="filter-item",
                ),
            ],
            className="filters-card",
        ),
        html.Div(id="kpis", className="kpis"),
        html.Div(
            [
                html.Div("Analyse détaillée par indicateur", className="section-title"),
                html.Div(
                    "Choisissez un indicateur à explorer dans le temps, par client, produit, pays ou employé.",
                    className="section-subtitle",
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div("Indicateur détaillé", className="filter-label"),
                                dcc.Dropdown(
                                    id="graph-selector",
                                    options=[
                                        {"label": "CA par mois", "value": "ca_mensuel"},
                                        {"label": "Nombre de commandes par mois", "value": "cmd_mensuelles"},
                                        {"label": "Top 10 produits par CA", "value": "top_produits"},
                                        {"label": "Top 5 clients par CA", "value": "top_clients"},
                                        {"label": "CA par pays (barres)", "value": "ca_pays"},
                                        {"label": "CA par catégorie de produits", "value": "ca_categorie"},
                                        {"label": "CA par employé", "value": "ca_employe"},
                                        {"label": "Délai moyen de livraison par mois", "value": "delai_livraison"},
                                        {"label": "Taux de remise moyen par mois", "value": "taux_remise"},
                                        {"label": "Produits non vendus (par catégorie)", "value": "produits_jamais"},
                                        {"label": "Carte monde - CA par pays", "value": "map_ca_pays"},
                                        {"label": "Clustering clients (CA vs commandes)", "value": "cluster_clients"},
                                    ],
                                    value="ca_mensuel",
                                    clearable=False,
                                ),
                            ],
                            className="filter-item filter-item--compact",
                        ),
                    ],
                    className="graph-select-row",
                ),
                dcc.Graph(id="graph-display"),
            ],
            className="graph-section",
        ),
    ],
    className="page",
)


@app.callback(
    [
        Output("kpis", "children"),
        Output("graph-display", "figure"),
    ],
    [
        Input("date-filter", "start_date"),
        Input("date-filter", "end_date"),
        Input("country-filter", "value"),
        Input("category-filter", "value"),
        Input("graph-selector", "value"),
    ],
)
def update_dashboard(start_date, end_date, countries, categories, graph_choice):
    df = apply_filters(fact_df, (start_date, end_date), countries, categories)

    ca_total = df["revenue"].sum()
    nb_cmd = df["orderid"].nunique()
    nb_clients = df["customerid"].nunique()
    panier = ca_total / nb_cmd if nb_cmd else 0
    qty_moy = df["quantity"].sum() / nb_cmd if nb_cmd else 0
    delai_moy = df["delivery_days"].mean() if not df["delivery_days"].dropna().empty else 0
    if df["gross_amount"].sum() > 0:
        taux_remise = (df["discount"] * df["gross_amount"]).sum() / df["gross_amount"].sum()
    else:
        taux_remise = 0.0

    # Produits jamais commandés sur la période / filtres sélectionnés
    produits_univers = products_df.copy()
    if categories:
        produits_univers = produits_univers[produits_univers["categoryid"].isin(categories)]
    produits_utilises = df["productid"].dropna().unique()
    produits_jamais_df = produits_univers[~produits_univers["productid"].isin(produits_utilises)]
    nb_produits_jamais = int(len(produits_jamais_df))

    def kpi_card(label: str, value: str) -> html.Div:
        return html.Div(
            [html.Div(label, className="kpi-label"), html.Div(value, className="kpi-value")],
            className="kpi-card",
        )

    kpis_div = [
        kpi_card("CA total (période filtrée)", f"{ca_total:,.0f}"),
        kpi_card("Nombre de commandes", f"{nb_cmd}"),
        kpi_card("Clients uniques", f"{nb_clients}"),
        kpi_card("Panier moyen (CA / commande)", f"{panier:,.0f}"),
        kpi_card("Articles moyens / commande", f"{qty_moy:,.2f}"),
        kpi_card("Délai moyen de livraison (jours)", f"{delai_moy:,.1f}"),
        kpi_card("Taux de remise moyen", f"{taux_remise * 100:,.1f}%"),
        kpi_card("Produits non vendus (période)", f"{nb_produits_jamais}"),
    ]

    # --- Figures ---
    def _style_title(fig):
        fig.update_layout(
            title_font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=16, color="#111827"),
            title_x=0.01,
        )
        return fig

    ca_mensuel = df.groupby("ordermonth")["revenue"].sum().reset_index()
    fig_ca_mois = px.line(
        ca_mensuel,
        x="ordermonth",
        y="revenue",
        title="Évolution du chiffre d'affaires par mois",
    )
    fig_ca_mois.update_traces(
        hovertemplate="Mois : %{x|%m/%Y}<br>CA : %{y:,.0f} €<extra></extra>",
        line_color="#4f46e5",
    )
    _style_title(fig_ca_mois)

    top_prod = (
        df.groupby(["productid", "productname"])["revenue"]
        .sum()
        .nlargest(10)
        .reset_index()
        .sort_values("revenue")
    )
    fig_top_prod = px.bar(
        top_prod,
        x="revenue",
        y="productname",
        orientation="h",
        title="Top 10 produits par chiffre d'affaires",
    )
    fig_top_prod.update_traces(
        hovertemplate="Produit : %{y}<br>CA : %{x:,.0f} €<extra></extra>",
        marker_color="#22c55e",
    )
    _style_title(fig_top_prod)

    ca_pays = df.groupby("country")["revenue"].sum().reset_index().sort_values("revenue", ascending=False)
    fig_ca_pays = px.bar(
        ca_pays,
        x="country",
        y="revenue",
        title="Chiffre d'affaires par pays",
    )
    fig_ca_pays.update_traces(
        hovertemplate="Pays : %{x}<br>CA : %{y:,.0f} €<extra></extra>",
        marker_color="#f97316",
    )
    _style_title(fig_ca_pays)

    top_clients = (
        df.groupby(["customerid", "companyname"])["revenue"]
        .sum()
        .nlargest(5)
        .reset_index()
        .sort_values("revenue")
    )
    fig_top_clients = px.bar(
        top_clients,
        x="revenue",
        y="companyname",
        orientation="h",
        title="Top 5 clients par chiffre d'affaires",
    )
    fig_top_clients.update_traces(
        hovertemplate="Client : %{y}<br>CA : %{x:,.0f} €<extra></extra>",
        marker_color="#ec4899",
    )
    _style_title(fig_top_clients)

    cmd_mois = df.groupby("ordermonth")["orderid"].nunique().reset_index()
    fig_cmd_mois = px.line(
        cmd_mois,
        x="ordermonth",
        y="orderid",
        title="Évolution du nombre de commandes par mois",
    )
    fig_cmd_mois.update_traces(
        hovertemplate="Mois : %{x|%m/%Y}<br>Nombre de commandes : %{y}<extra></extra>",
        line_color="#0ea5e9",
    )
    _style_title(fig_cmd_mois)

    delai = df.groupby("ordermonth")["delivery_days"].mean().reset_index()
    fig_delai = px.line(
        delai,
        x="ordermonth",
        y="delivery_days",
        title="Délai moyen de livraison par mois (en jours)",
    )
    fig_delai.update_traces(
        hovertemplate="Mois : %{x|%m/%Y}<br>Délai moyen : %{y:,.1f} j<extra></extra>",
        line_color="#facc15",
    )
    _style_title(fig_delai)

    # Taux de remise moyen par mois (pondéré par le montant brut)
    if not df.empty and df["gross_amount"].sum() > 0:
        remise_mois = (
            df.groupby("ordermonth")
            .apply(
                lambda g: (g["discount"] * g["gross_amount"]).sum() / g["gross_amount"].sum()
                if g["gross_amount"].sum() > 0
                else 0
            )
            .reset_index(name="discount_rate")
        )
    else:
        remise_mois = df.groupby("ordermonth")["discount"].mean().reset_index(name="discount_rate")
    fig_remise = px.line(
        remise_mois,
        x="ordermonth",
        y="discount_rate",
        title="Taux de remise moyen par mois",
    )
    fig_remise.update_traces(
        hovertemplate="Mois : %{x|%m/%Y}<br>Taux de remise : %{y:.1%}<extra></extra>",
        line_color="#e11d48",
    )
    _style_title(fig_remise)

    # CA par catégorie
    ca_categorie = (
        df.groupby("categoryname")["revenue"]
        .sum()
        .reset_index()
        .sort_values("revenue")
    )
    fig_ca_categorie = px.bar(
        ca_categorie,
        x="revenue",
        y="categoryname",
        orientation="h",
        title="Chiffre d'affaires par catégorie de produits",
    )
    fig_ca_categorie.update_traces(
        hovertemplate="Catégorie : %{y}<br>CA : %{x:,.0f} €<extra></extra>",
        marker_color="#8b5cf6",
    )
    _style_title(fig_ca_categorie)

    # CA par employé (nom complet)
    ca_employe = (
        df.groupby("employee_name")["revenue"]
        .sum()
        .reset_index()
        .sort_values("revenue")
    )
    fig_ca_employe = px.bar(
        ca_employe,
        x="revenue",
        y="employee_name",
        orientation="h",
        title="Chiffre d'affaires par employé",
    )
    fig_ca_employe.update_traces(
        hovertemplate="Employé : %{y}<br>CA : %{x:,.0f} €<extra></extra>",
        marker_color="#14b8a6",
    )
    _style_title(fig_ca_employe)

    # Produits jamais commandés par catégorie
    jamais_par_cat = (
        produits_jamais_df.groupby("categoryid")["productid"]
        .count()
        .reset_index(name="nb_produits")
        .merge(categories_df[["categoryid", "categoryname"]], on="categoryid", how="left")
        .sort_values("nb_produits")
    )
    fig_produits_jamais = px.bar(
        jamais_par_cat,
        x="nb_produits",
        y="categoryname",
        orientation="h",
        title="Produits non vendus sur la période (par catégorie)",
    )
    fig_produits_jamais.update_traces(
        hovertemplate="Catégorie : %{y}<br>Produits non vendus : %{x}<extra></extra>",
        marker_color="#6b7280",
    )
    _style_title(fig_produits_jamais)

    # Carte monde – vue d'ensemble du CA par pays
    fig_map = px.choropleth(
        ca_pays,
        locations="country",
        locationmode="country names",
        color="revenue",
        color_continuous_scale="Viridis",
        title="Vue d'ensemble mondiale - chiffre d'affaires par pays",
    )
    fig_map.update_traces(
        hovertemplate="Pays : %{location}<br>CA : %{z:,.0f} €<extra></extra>"
    )
    _style_title(fig_map)

    # Clustering clients (RFM simplifiée) : choix automatique du meilleur k par silhouette
    clients_features = (
        df.groupby(["customerid", "companyname"])
        .agg(
            ca_client=("revenue", "sum"),
            nb_commandes=("orderid", "nunique"),
            qte_totale=("quantity", "sum"),
        )
        .reset_index()
    )

    # Produits les plus vendus par client (pour enrichir le hover des clusters)
    top_products_per_client = (
        df.groupby(["customerid", "companyname", "productname"])["revenue"]
        .sum()
        .reset_index()
    )
    top_products_per_client = (
        top_products_per_client.sort_values(["customerid", "revenue"], ascending=[True, False])
        .groupby(["customerid", "companyname"])
        .head(3)
        .groupby(["customerid", "companyname"])["productname"]
        .apply(lambda s: ", ".join(s))
        .reset_index(name="top_products")
    )

    clients_features = clients_features.merge(
        top_products_per_client,
        on=["customerid", "companyname"],
        how="left",
    )
    clients_features["top_products"] = clients_features["top_products"].fillna("Non déterminé")

    n_clients = len(clients_features)
    if n_clients >= 3:
        X = clients_features[["ca_client", "nb_commandes", "qte_totale"]].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Recherche du meilleur k en fonction du silhouette score
        possible_ks = [k for k in range(2, min(8, n_clients))]
        best_k = None
        best_score = -1
        best_labels = None

        for k in possible_ks:
            try:
                kmeans_tmp = KMeans(n_clusters=k, random_state=42, n_init="auto")
                labels_tmp = kmeans_tmp.fit_predict(X_scaled)
                score_tmp = silhouette_score(X_scaled, labels_tmp)
                if score_tmp > best_score:
                    best_score = score_tmp
                    best_k = k
                    best_labels = labels_tmp
            except Exception:
                continue

        if best_k is None:
            best_k = 2
            kmeans = KMeans(n_clusters=best_k, random_state=42, n_init="auto")
            best_labels = kmeans.fit_predict(X_scaled)
            best_score = silhouette_score(X_scaled, best_labels)

        labels = best_labels
        sil_score = best_score

        clients_features["cluster"] = labels
        clients_features["cluster_label"] = "Cluster " + clients_features["cluster"].astype(str)

        fig_cluster = px.scatter(
            clients_features,
            x="nb_commandes",
            y="ca_client",
            color="cluster_label",
            hover_name="companyname",
            custom_data=["customerid", "top_products"],
            title=(
                "Segmentation des clients - CA vs nombre de commandes"
                f"<br>Nombre de groupes retenu automatiquement : k = {best_k}"
                f" (indice de silhouette = {sil_score:.2f})"
            ),
        )
        fig_cluster.update_layout(
            xaxis_title="Nombre de commandes par client",
            yaxis_title="Chiffre d'affaires client",
            legend_title_text="Groupe de clients",
        )
        fig_cluster.update_traces(
            hovertemplate=(
                "Client : %{hovertext} (ID : %{customdata[0]})"
                "<br>Nombre de commandes : %{x}"
                "<br>Chiffre d'affaires : %{y:,.0f} €"
                "<br>Top ventes : %{customdata[1]}"
                "<extra></extra>"
            )
        )
    else:
        fig_cluster = fig_ca_mois

    # Formats simples
    fig_ca_mois.update_layout(yaxis_title="CA", xaxis_title="Mois")
    fig_top_prod.update_layout(xaxis_title="CA", yaxis_title="Produit")
    fig_ca_pays.update_layout(xaxis_title="Pays", yaxis_title="CA")
    fig_top_clients.update_layout(xaxis_title="CA", yaxis_title="Client")
    fig_cmd_mois.update_layout(yaxis_title="# commandes", xaxis_title="Mois")
    fig_delai.update_layout(yaxis_title="Jours", xaxis_title="Mois")
    fig_remise.update_layout(yaxis_title="Taux de remise", xaxis_title="Mois")
    fig_ca_categorie.update_layout(xaxis_title="CA", yaxis_title="Catégorie")
    fig_ca_employe.update_layout(xaxis_title="CA", yaxis_title="Employé")
    fig_produits_jamais.update_layout(xaxis_title="# produits", yaxis_title="Catégorie")
    fig_map.update_layout(coloraxis_colorbar_title="CA")

    figures = {
        "ca_mensuel": fig_ca_mois,
        "top_produits": fig_top_prod,
        "ca_pays": fig_ca_pays,
        "top_clients": fig_top_clients,
        "cmd_mensuelles": fig_cmd_mois,
        "delai_livraison": fig_delai,
        "taux_remise": fig_remise,
        "ca_categorie": fig_ca_categorie,
        "ca_employe": fig_ca_employe,
        "produits_jamais": fig_produits_jamais,
        "map_ca_pays": fig_map,
        "cluster_clients": fig_cluster,
    }

    selected_fig = figures.get(graph_choice, fig_ca_mois)

    return kpis_div, selected_fig





if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(host="0.0.0.0", port=port, debug=False)

