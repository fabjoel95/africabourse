import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from datetime import datetime, timedelta
from PIL import Image
import io

# Configuration de la page
st.set_page_config(
    page_title="BRVM Analytics Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dictionnaire de correspondance Ticker → Nom d'entreprise
COMPANY_NAMES = {
    'ABJC': 'Servair - Abidjan',
    'BICB':'Banque Internationale pour l\'Industrie et le Commerce du Bénin (BIIC)',
    'BOAB': 'Bank of Africa – Bénin',
    'BOAC': 'Bank of Africa – Côte d\'Ivoire',
    'BOAM': 'Bank of Africa – Mali',
    'BOAN': 'Bank of Africa – Niger',
    'BOAS': 'Bank of Africa – Sénégal',
    'BNBC': 'Bernabé Côte d\'Ivoire',
    'ORGT': 'Oragroup – Togo',
    'BICC': 'Banque Internationale pour le Commerce et l’Industrie de Côte d’Ivoire (BICICI)',
    'BOABF': 'Bank of Africa – Burkina Faso',
    'CABC': 'SICABLE – Société Ivoirienne de Câbles',
    'CBIBF': 'Coris Bank International – Burkina Faso',
    'CFAC': 'CFAO Motors – Côte d\'Ivoire',
    'PRSC': 'TRACTAFRIC MOTORS COTE D\'IVOIRE',
    'SDCC': 'SODECI – Société de Distribution d\'Eau de Côte d\'Ivoire',
    'CIEC': 'Compagnie Ivoirienne d\'Électricité',
    'ECOC': 'Ecobank Côte d\'Ivoire',
    'ETIT': 'Ecobank Transnational Incorporated (Togo)',
    'FTSC': 'Filtisac Côte d\'Ivoire',
    'LNBB': 'Loterie Nationale du Bénin',
    'NEIC': 'NEI-CEDA Côte d\'Ivoire',
    'NSBC': 'NSIA Banque Côte d\'Ivoire',
    'NTLC': 'Nestlé Côte d\'Ivoire',
    'ONTBF': 'Onatel Burkina Faso',
    'ORAC': 'Orange Côte d\'Ivoire',
    'PALC': 'PALM Côte d\'Ivoire',
    'SAFC': 'SAFCA (Alios Finance Côte d\'Ivoire)',
    'SCRC': 'Sucrivoire Côte d\'Ivoire',
    'SDSC': 'Bolloré Africa Logistics Côte d\'Ivoire',
    'SEMC': 'Crown Societe Ivoirienne d\'Emballage Metallique SA',
    'SGBC': 'Société Générale Côte d\'Ivoire',
    'SHEC': 'VIVO Energy Côte d\'Ivoire',
    'SIBC': 'Société Ivoirienne de Banque',
    'SICC': 'SICOR Côte d\'Ivoire ',
    'SIVC': 'Air Liquide Côte d\'Ivoire',
    'SLBC': 'Solibra Côte d\'Ivoire',
    'SMBC': 'SMB Côte d\'Ivoire',
    'SNTS': 'SONATEL Sénégal',
    'SOGC': 'SOGB Côte d\'Ivoire',
    'SPHC': 'SAPH Côte d\'Ivoire',
    'STAC': 'SETAO Côte d\'Ivoire',
    'STBC': 'SITAB Côte d\'Ivoire',
    'SVOC': 'Movis Côte d\'Ivoire (ex-SDV Logistique)',
    'TTLC': 'TotalEnergies Marketing Côte d\'Ivoire',
    'TTLS': 'TotalEnergies Marketing Sénégal',
    'UNLC': 'Unilever Côte d\'Ivoire',
    'UNXC': 'Uniwax Côte d\'Ivoire'
}

def get_company_name(ticker):
    """Retourne le nom de l'entreprise associé au ticker"""
    return COMPANY_NAMES.get(ticker, ticker)

def calculate_technical_indicators(df):
    """Calcule les indicateurs techniques"""
    df = df.copy()
    df = df.sort_values('Date')
    
    # Moyennes mobiles
    df['MA_20'] = df['Close'].rolling(window=20, min_periods=1).mean()
    df['MA_50'] = df['Close'].rolling(window=50, min_periods=1).mean()
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / (loss + 0.0001)
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    df['BB_Middle'] = df['Close'].rolling(window=20, min_periods=1).mean()
    bb_std = df['Close'].rolling(window=20, min_periods=1).std()
    df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
    df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
    
    # MACD
    exp1 = df['Close'].ewm(span=12, min_periods=1).mean()
    exp2 = df['Close'].ewm(span=26, min_periods=1).mean()
    df['MACD'] = exp1 - exp2
    df['MACD_Signal'] = df['MACD'].ewm(span=9, min_periods=1).mean()
    df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
    
    # Rendements et Volatilité
    df['Returns'] = df['Close'].pct_change()
    df['Volatility'] = df['Returns'].rolling(window=20, min_periods=1).std() * np.sqrt(252)
    
    return df

def calculate_risk_metrics(df):
    """Calcule les métriques de gestion des risques"""
    if len(df) < 2:
        return {}
    
    returns = df['Close'].pct_change().dropna()
    
    if len(returns) == 0:
        return {}
    
    # Métriques de base
    annual_return = returns.mean() * 252
    annual_volatility = returns.std() * np.sqrt(252)
    sharpe_ratio = annual_return / annual_volatility if annual_volatility > 0 else 0
    
    # Value at Risk (VaR)
    var_95 = np.percentile(returns, 5)
    var_99 = np.percentile(returns, 1)
    
    # Conditional Value at Risk (CVaR)
    cvar_95 = returns[returns <= var_95].mean() if len(returns[returns <= var_95]) > 0 else var_95
    cvar_99 = returns[returns <= var_99].mean() if len(returns[returns <= var_99]) > 0 else var_99
    
    # Maximum Drawdown
    cumulative_returns = (1 + returns).cumprod()
    rolling_max = cumulative_returns.expanding().max()
    drawdown = (cumulative_returns - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    
    # Downside Deviation
    negative_returns = returns[returns < 0]
    downside_deviation = negative_returns.std() * np.sqrt(252) if len(negative_returns) > 0 else 0
    
    # Sortino Ratio
    sortino_ratio = annual_return / downside_deviation if downside_deviation > 0 else 0
    
    # Calmar Ratio
    calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown < 0 else 0
    
    # Beta (par rapport au marché - simulé)
    market_returns = returns.rolling(window=min(252, len(returns))).mean()
    if len(market_returns.dropna()) > 1 and market_returns.std() > 0:
        beta = returns.cov(market_returns) / market_returns.var()
    else:
        beta = 1.0
    
    return {
        'Rendement Annuel': annual_return * 100,
        'Volatilité Annuelle': annual_volatility * 100,
        'Ratio de Sharpe': sharpe_ratio,
        'Ratio de Sortino': sortino_ratio,
        'Ratio de Calmar': calmar_ratio,
        'VaR 95%': var_95 * 100,
        'VaR 99%': var_99 * 100,
        'CVaR 95%': cvar_95 * 100,
        'CVaR 99%': cvar_99 * 100,
        'Drawdown Maximum': max_drawdown * 100,
        'Déviation à la Baisse': downside_deviation * 100,
        'Beta': beta
    }

def predict_prices(data, days_ahead=7):
    """Prédiction des prix avec différentes méthodes"""
    if len(data) < 10:
        return None, None, None
    
    recent_data = data.tail(min(60, len(data)))
    
    # Calcul de la tendance
    x = np.arange(len(recent_data))
    z = np.polyfit(x, recent_data['Close'], 1)
    trend_slope = z[0]
    
    # Volatilité récente
    volatility = recent_data['Close'].pct_change().std()
    if pd.isna(volatility) or volatility == 0:
        volatility = 0.02
    
    current_price = data['Close'].iloc[-1]
    
    # Génération des prédictions avec composante de retour à la moyenne
    predictions = []
    price = current_price
    mean_reversion_factor = 0.95
    
    for i in range(days_ahead):
        trend_component = trend_slope * (mean_reversion_factor ** i)
        random_component = np.random.normal(0, volatility * price * 0.4)
        price = price + trend_component + random_component
        price = np.clip(price, current_price * 0.3, current_price * 2.0)
        predictions.append(price)
    
    predictions = np.array(predictions)
    
    # Intervalles de confiance adaptatifs
    confidence_mult = np.sqrt(np.arange(1, days_ahead + 1))
    base_confidence = volatility * current_price * 1.96
    
    upper_bound = predictions + base_confidence * confidence_mult
    lower_bound = predictions - base_confidence * confidence_mult
    lower_bound = np.maximum(lower_bound, current_price * 0.1)
    
    return predictions, upper_bound, lower_bound

def main():
    # Chemin vers ton image
    image_path = r"C:\Users\ekpinda\Documents\Gestion de Portefeuille AAM\Analyse Actions\logo.png"

    # Afficher l'image si elle existe
    try:
        img = Image.open(image_path)
        st.image(img, caption="AAM SA", use_container_width=True)
    except:
        pass  # Ignorer si l'image n'existe pas
    
    st.title("🏦 AFRICABOURSE ASSET MANAGEMENT")
    st.header("Gestion de Portefeuille")
    st.markdown("### Analyse et Prédiction des Actions de la Bourse Régionale des Valeurs Mobilières")
    
    # Section d'upload obligatoire
    st.sidebar.header("📁 Import des Données")
    uploaded_file = st.sidebar.file_uploader(
        "⚠️ Uploadez votre fichier Excel/CSV (OBLIGATOIRE)", 
        type=['xlsx', 'xls', 'csv'],
        help="Format requis: Date, Open, High, Low, Close, Ticker"
    )
    
    if uploaded_file is None:
        st.warning("⚠️ Veuillez uploader votre fichier de données pour commencer l'analyse.")
        st.markdown("""
        ### Format de fichier requis :
        - **Colonnes obligatoires :** Date, Open, High, Low, Close, Ticker
        - **Formats supportés :** .xlsx, .xls, .csv
        - **Une ligne par jour et par société**
        
        Exemple de structure :
        ```
        Date       | Open | High | Low  | Close | Ticker
        2023-01-01 | 1500 | 1520 | 1480 | 1510  | ABJC
        2023-01-02 | 1510 | 1530 | 1490 | 1520  | ABJC
        ```
        """)
        return
    
    # Chargement des données
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        
        # Validation des colonnes
        required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Ticker']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            st.error(f"❌ Colonnes manquantes dans le fichier : {missing_cols}")
            st.info(f"Colonnes présentes : {list(df.columns)}")
            return
        
        df['Date'] = pd.to_datetime(df['Date'])
        st.success(f"✅ Fichier chargé avec succès! ({len(df):,} lignes, {df['Ticker'].nunique()} sociétés)")
        
    except Exception as e:
        st.error(f"❌ Erreur lors du chargement du fichier : {str(e)}")
        return
    
    # Contrôles de sélection
    st.sidebar.header("🎯 Paramètres d'Analyse")
    
    # Sélection de la société avec affichage du nom complet
    tickers = sorted(df['Ticker'].unique())
    
    # Créer un format d'affichage "TICKER - Nom Entreprise"
    ticker_options = {ticker: f"{ticker} - {get_company_name(ticker)}" for ticker in tickers}
    
    selected_display = st.sidebar.selectbox(
        "📊 Sélectionnez une Société", 
        options=list(ticker_options.values()),
        index=0
    )
    
    # Extraire le ticker sélectionné
    selected_ticker = [k for k, v in ticker_options.items() if v == selected_display][0]
    company_name = get_company_name(selected_ticker)
    
    # Afficher l'entreprise sélectionnée
    st.sidebar.success(f"**Entreprise :** {company_name}")
    
    # Sélection des dates
    min_date = df['Date'].min().date()
    max_date = df['Date'].max().date()
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input(
            "📅 Date de début",
            value=min_date,
            min_value=min_date,
            max_value=max_date
        )
    
    with col2:
        end_date = st.date_input(
            "📅 Date de fin",
            value=max_date,
            min_value=min_date,
            max_value=max_date
        )
    
    if start_date >= end_date:
        st.error("❌ La date de début doit être antérieure à la date de fin")
        return
    
    # Filtrage des données
    ticker_data = df[
        (df['Ticker'] == selected_ticker) & 
        (df['Date'].dt.date >= start_date) & 
        (df['Date'].dt.date <= end_date)
    ].copy()
    
    ticker_data = ticker_data.sort_values('Date').reset_index(drop=True)
    
    if len(ticker_data) == 0:
        st.warning("❌ Aucune donnée disponible pour cette sélection.")
        return
    
    # Calcul des indicateurs
    ticker_data = calculate_technical_indicators(ticker_data)
    risk_metrics = calculate_risk_metrics(ticker_data)
    
    # Affichage du nom de l'entreprise en grand
    st.markdown(f"## 📊 {company_name}")
    st.markdown(f"**Ticker :** `{selected_ticker}`")
    st.divider()
    
    # Métriques principales
    col1, col2, col3, col4 = st.columns(4)
    
    current_price = ticker_data['Close'].iloc[-1]
    if len(ticker_data) > 1:
        prev_price = ticker_data['Close'].iloc[-2]
        change = current_price - prev_price
        change_pct = (change / prev_price) * 100 if prev_price != 0 else 0
    else:
        change, change_pct = 0, 0
    
    with col1:
        st.metric("Prix Actuel", f"{current_price:,.0f} FCFA", f"{change:+.0f} ({change_pct:+.1f}%)")
    
    with col2:
        vol_annual = risk_metrics.get('Volatilité Annuelle', 0)
        st.metric("Volatilité Annuelle", f"{vol_annual:.1f}%")
    
    with col3:
        max_price = ticker_data['High'].max()
        min_price = ticker_data['Low'].min()
        st.metric("Max/Min Période", f"{max_price:,.0f} / {min_price:,.0f}")
    
    with col4:
        if len(ticker_data) > 1:
            total_return = ((current_price / ticker_data['Close'].iloc[0]) - 1) * 100
        else:
            total_return = 0
        st.metric("Rendement Période", f"{total_return:+.1f}%")
    
    # Onglets principaux
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📈 Analyse Technique", 
        "⚠️ Gestion des Risques", 
        "🔮 Prédiction 1 Semaine", 
        "📅 Prédiction 1 Mois", 
        "📊 Prédiction 6 Mois",
        "🎯 Indicateurs Techniques"
    ])
    
    with tab1:
        # Graphique principal avec chandelier
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                           vertical_spacing=0.1,
                           row_heights=[0.8, 0.2])
        
        # Chandelier
        fig.add_trace(go.Candlestick(
            x=ticker_data['Date'],
            open=ticker_data['Open'],
            high=ticker_data['High'],
            low=ticker_data['Low'],
            close=ticker_data['Close'],
            name=company_name
        ), row=1, col=1)
        
        # Moyennes mobiles
        fig.add_trace(go.Scatter(
            x=ticker_data['Date'], 
            y=ticker_data['MA_20'],
            name='MA 20', 
            line=dict(color='orange', width=2)
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            x=ticker_data['Date'], 
            y=ticker_data['MA_50'],
            name='MA 50', 
            line=dict(color='blue', width=2)
        ), row=1, col=1)
        
        # Volume simulé
        price_volatility = ticker_data['Close'].pct_change().abs()
        volume_base = 5000
        volume_sim = (volume_base * (1 + price_volatility * 10)).fillna(volume_base).astype(int)
        
        fig.add_trace(go.Bar(
            x=ticker_data['Date'], 
            y=volume_sim,
            name='Volume Estimé', 
            marker_color='lightblue',
            opacity=0.7
        ), row=2, col=1)
        
        fig.update_layout(
            title=f"Analyse Technique - {company_name} ({start_date} à {end_date})",
            height=700,
            xaxis_rangeslider_visible=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("⚠️ Métriques de Gestion des Risques")
        
        if risk_metrics:
            # Métriques de performance
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Ratio de Sharpe", 
                    f"{risk_metrics['Ratio de Sharpe']:.2f}",
                    help="Rendement ajusté du risque (>1 = bon, >2 = excellent)"
                )
                st.metric(
                    "Ratio de Sortino", 
                    f"{risk_metrics['Ratio de Sortino']:.2f}",
                    help="Rendement ajusté du risque de baisse"
                )
            
            with col2:
                st.metric(
                    "VaR 95%", 
                    f"{risk_metrics['VaR 95%']:+.2f}%",
                    help="Perte maximale probable à 95% de confiance"
                )
                st.metric(
                    "VaR 99%", 
                    f"{risk_metrics['VaR 99%']:+.2f}%",
                    help="Perte maximale probable à 99% de confiance"
                )
            
            with col3:
                st.metric(
                    "CVaR 95%", 
                    f"{risk_metrics['CVaR 95%']:+.2f}%",
                    help="Perte moyenne conditionnelle (pire que VaR)"
                )
                st.metric(
                    "Drawdown Max", 
                    f"{risk_metrics['Drawdown Maximum']:+.2f}%",
                    help="Plus grande perte depuis un pic historique"
                )
            
            with col4:
                st.metric(
                    "Beta", 
                    f"{risk_metrics['Beta']:.2f}",
                    help="Sensibilité par rapport au marché (1 = marché, >1 = plus volatile)"
                )
                st.metric(
                    "Ratio de Calmar", 
                    f"{risk_metrics['Ratio de Calmar']:.2f}",
                    help="Rendement / Drawdown maximum"
                )
            
            # Graphique de drawdown
            if len(ticker_data) > 1:
                returns = ticker_data['Close'].pct_change().dropna()
                cumulative_returns = (1 + returns).cumprod()
                rolling_max = cumulative_returns.expanding().max()
                drawdown = (cumulative_returns - rolling_max) / rolling_max * 100
                
                fig_dd = go.Figure()
                fig_dd.add_trace(go.Scatter(
                    x=ticker_data['Date'][1:], 
                    y=drawdown,
                    fill='tozeroy',
                    name='Drawdown',
                    line_color='red',
                    fillcolor='rgba(255,0,0,0.3)'
                ))
                fig_dd.update_layout(
                    title="Évolution du Drawdown (%)",
                    xaxis_title="Date",
                    yaxis_title="Drawdown (%)",
                    height=400
                )
                st.plotly_chart(fig_dd, use_container_width=True)
            
            # Tableau des métriques
            st.subheader("📊 Tableau des Risques")
            risk_df = pd.DataFrame({
                'Métrique': list(risk_metrics.keys()),
                'Valeur': [f"{v:.2f}{'%' if 'VaR' in k or 'CVaR' in k or '%' in k or 'Drawdown' in k or 'Annuel' in k or 'Baisse' in k else ''}" 
                          for k, v in risk_metrics.items()]
            })
            st.dataframe(risk_df, use_container_width=True, hide_index=True)
        
        else:
            st.warning("Pas assez de données pour calculer les métriques de risque.")
    
    def create_prediction_tab(period_name, days):
        """Créer un onglet de prédiction"""
        st.subheader(f"🔮 Prédictions sur {period_name}")
        
        # Calcul des prédictions
        np.random.seed(42)
        predictions, upper_bound, lower_bound = predict_prices(ticker_data, days)
        
        if predictions is not None:
            # Génération des dates futures
            last_date = ticker_data['Date'].iloc[-1]
            future_dates = []
            current_date = last_date
            
            days_added = 0
            while days_added < days:
                current_date += timedelta(days=1)
                if current_date.weekday() < 5:
                    future_dates.append(current_date)
                    days_added += 1
            
            # Graphique des prédictions
            fig_pred = go.Figure()
            
            # Données historiques récentes
            recent_data = ticker_data.tail(min(60, len(ticker_data)))
            fig_pred.add_trace(go.Scatter(
                x=recent_data['Date'], 
                y=recent_data['Close'],
                name='Historique', 
                line=dict(color='blue', width=2)
            ))
            
            # Ligne de liaison
            fig_pred.add_trace(go.Scatter(
                x=[recent_data['Date'].iloc[-1], future_dates[0]], 
                y=[recent_data['Close'].iloc[-1], predictions[0]],
                name='Liaison', 
                line=dict(color='gray', dash='dash'),
                showlegend=False
            ))
            
            # Prédictions
            fig_pred.add_trace(go.Scatter(
                x=future_dates, 
                y=predictions,
                name='Prédictions', 
                line=dict(color='red', width=3)
            ))
            
            # Intervalles de confiance
            fig_pred.add_trace(go.Scatter(
                x=future_dates, 
                y=upper_bound,
                fill=None, 
                mode='lines', 
                line_color='rgba(255,0,0,0)',
                showlegend=False
            ))
            
            fig_pred.add_trace(go.Scatter(
                x=future_dates, 
                y=lower_bound,
                fill='tonexty', 
                mode='lines', 
                line_color='rgba(255,0,0,0)',
                name='Intervalle 95%', 
                fillcolor='rgba(255,0,0,0.2)'
            ))
            
            fig_pred.update_layout(
                title=f"Prédictions {period_name} - {company_name}",
                xaxis_title="Date",
                yaxis_title="Prix (FCFA)",
                height=600,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig_pred, use_container_width=True)
            
            # Métriques de prédiction
            col1, col2, col3, col4 = st.columns(4)
            
            final_prediction = predictions[-1]
            pred_return = ((final_prediction / current_price) - 1) * 100
            pred_volatility = np.std(predictions) / np.mean(predictions) * 100
            confidence_range = ((upper_bound[-1] - lower_bound[-1]) / final_prediction) * 100
            
            with col1:
                st.metric("Prix Final Prévu", f"{final_prediction:,.0f} FCFA")
            
            with col2:
                st.metric("Rendement Prévu", f"{pred_return:+.1f}%")
            
            with col3:
                st.metric("Volatilité Prédictions", f"{pred_volatility:.1f}%")
            
            with col4:
                st.metric("Plage de Confiance", f"±{confidence_range:.1f}%")
            
            # Tableau des prédictions
            st.subheader(f"📅 Prédictions ({period_name})")
            
            sample_size = min(10, len(predictions))
            step = max(1, len(predictions) // sample_size)
            sample_indices = range(0, len(predictions), step)[:sample_size]
            
            pred_sample_df = pd.DataFrame({
                'Date': [future_dates[i].strftime('%Y-%m-%d') for i in sample_indices],
                'Prix Prévu (FCFA)': [f"{predictions[i]:,.0f}" for i in sample_indices],
                'Borne Sup. (FCFA)': [f"{upper_bound[i]:,.0f}" for i in sample_indices],
                'Borne Inf. (FCFA)': [f"{lower_bound[i]:,.0f}" for i in sample_indices],
                'Variation (%)': [f"{((predictions[i]/current_price)-1)*100:+.1f}" for i in sample_indices]
            })
            
            st.dataframe(pred_sample_df, use_container_width=True, hide_index=True)
            
            # Analyse des tendances
            st.subheader("📈 Analyse des Tendances")
            
            trend_direction = "Haussière" if pred_return > 2 else ("Baissière" if pred_return < -2 else "Stable")
            trend_strength = "Forte" if abs(pred_return) > 10 else ("Modérée" if abs(pred_return) > 5 else "Faible")
            
            col1, col2 = st.columns(2)
            with col1:
                st.info(f"**Tendance :** {trend_direction} ({trend_strength})")
                
            with col2:
                risk_level = "Élevé" if confidence_range > 30 else ("Modéré" if confidence_range > 15 else "Faible")
                st.info(f"**Niveau de Risque :** {risk_level}")
        
        else:
            st.warning("Pas assez de données historiques pour générer des prédictions fiables.")
    
    with tab3:
        create_prediction_tab("1 Semaine", 7)
    
    with tab4:
        create_prediction_tab("1 Mois", 22)
    
    with tab5:
        create_prediction_tab("6 Mois", 130)
    
    with tab6:
        st.subheader("🎯 Indicateurs Techniques")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # RSI
            if 'RSI' in ticker_data.columns and not ticker_data['RSI'].isna().all():
                fig_rsi = go.Figure()
                fig_rsi.add_trace(go.Scatter(
                    x=ticker_data['Date'], 
                    y=ticker_data['RSI'],
                    name='RSI', 
                    line=dict(color='purple', width=2)
                ))
                fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Surachat (70)")
                fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Survente (30)")
                fig_rsi.add_hline(y=50, line_dash="dot", line_color="gray", annotation_text="Neutre (50)")
                
                fig_rsi.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.1)
                fig_rsi.add_hrect(y0=0, y1=30, fillcolor="green", opacity=0.1)
                
                fig_rsi.update_layout(
                    title="RSI (14 périodes)", 
                    yaxis_title="RSI",
                    yaxis=dict(range=[0, 100]),
                    height=400
                )
                st.plotly_chart(fig_rsi, use_container_width=True)
                
                current_rsi = ticker_data['RSI'].iloc[-1]
                if current_rsi > 70:
                    st.warning(f"⚠️ RSI = {current_rsi:.1f} - Signal de SURACHAT")
                elif current_rsi < 30:
                    st.success(f"✅ RSI = {current_rsi:.1f} - Signal de SURVENTE")
                else:
                    st.info(f"ℹ️ RSI = {current_rsi:.1f} - Zone NEUTRE")
        
        with col2:
            # MACD
            if all(col in ticker_data.columns for col in ['MACD', 'MACD_Signal', 'MACD_Histogram']):
                fig_macd = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                                       vertical_spacing=0.1,
                                       subplot_titles=['MACD Line & Signal', 'MACD Histogram'])
                
                fig_macd.add_trace(go.Scatter(
                    x=ticker_data['Date'], 
                    y=ticker_data['MACD'],
                    name='MACD', 
                    line=dict(color='blue', width=2)
                ), row=1, col=1)
                
                fig_macd.add_trace(go.Scatter(
                    x=ticker_data['Date'], 
                    y=ticker_data['MACD_Signal'],
                    name='Signal', 
                    line=dict(color='red', width=2)
                ), row=1, col=1)
                
                colors = ['green' if x >= 0 else 'red' for x in ticker_data['MACD_Histogram']]
                fig_macd.add_trace(go.Bar(
                    x=ticker_data['Date'], 
                    y=ticker_data['MACD_Histogram'],
                    name='Histogramme',
                    marker_color=colors
                ), row=2, col=1)
                
                fig_macd.update_layout(
                    title="MACD (12,26,9)", 
                    height=500
                )
                st.plotly_chart(fig_macd, use_container_width=True)
                
                current_macd = ticker_data['MACD'].iloc[-1]
                current_signal = ticker_data['MACD_Signal'].iloc[-1]
                
                if current_macd > current_signal:
                    st.success(f"✅ MACD au-dessus du signal - Tendance HAUSSIÈRE")
                else:
                    st.warning(f"⚠️ MACD en-dessous du signal - Tendance BAISSIÈRE")
        
        # Bollinger Bands
        if all(col in ticker_data.columns for col in ['BB_Upper', 'BB_Lower', 'BB_Middle']):
            st.subheader("📊 Bandes de Bollinger")
            
            fig_bb = go.Figure()
            
            fig_bb.add_trace(go.Scatter(
                x=ticker_data['Date'], 
                y=ticker_data['Close'],
                name='Prix', 
                line=dict(color='black', width=2)
            ))
            
            fig_bb.add_trace(go.Scatter(
                x=ticker_data['Date'], 
                y=ticker_data['BB_Upper'],
                name='BB Supérieure', 
                line=dict(color='red', dash='dash')
            ))
            
            fig_bb.add_trace(go.Scatter(
                x=ticker_data['Date'], 
                y=ticker_data['BB_Lower'],
                name='BB Inférieure', 
                line=dict(color='green', dash='dash'),
                fill='tonexty', 
                fillcolor='rgba(0,255,0,0.1)'
            ))
            
            fig_bb.add_trace(go.Scatter(
                x=ticker_data['Date'], 
                y=ticker_data['BB_Middle'],
                name='BB Moyenne (MA 20)', 
                line=dict(color='blue', width=2)
            ))
            
            fig_bb.update_layout(
                title="Bandes de Bollinger (20, 2)", 
                yaxis_title="Prix (FCFA)",
                height=500
            )
            st.plotly_chart(fig_bb, use_container_width=True)
            
            current_price = ticker_data['Close'].iloc[-1]
            bb_upper = ticker_data['BB_Upper'].iloc[-1]
            bb_lower = ticker_data['BB_Lower'].iloc[-1]
            bb_middle = ticker_data['BB_Middle'].iloc[-1]
            
            if current_price > bb_upper:
                st.warning("⚠️ Prix au-dessus de la bande supérieure - Possible SURACHAT")
            elif current_price < bb_lower:
                st.success("✅ Prix en-dessous de la bande inférieure - Possible SURVENTE")
            else:
                position = "au-dessus" if current_price > bb_middle else "en-dessous"
                st.info(f"ℹ️ Prix dans les bandes, {position} de la moyenne mobile")
        
        # Tableau des indicateurs actuels
        st.subheader("📋 Résumé des Indicateurs Actuels")
        
        indicators_data = []
        
        if 'RSI' in ticker_data.columns:
            rsi_val = ticker_data['RSI'].iloc[-1]
            rsi_signal = "Surachat" if rsi_val > 70 else ("Survente" if rsi_val < 30 else "Neutre")
            indicators_data.append(["RSI", f"{rsi_val:.1f}", rsi_signal])
        
        if 'MACD' in ticker_data.columns:
            macd_val = ticker_data['MACD'].iloc[-1]
            macd_signal = ticker_data['MACD_Signal'].iloc[-1]
            macd_trend = "Haussier" if macd_val > macd_signal else "Baissier"
            indicators_data.append(["MACD", f"{macd_val:.2f}", macd_trend])
        
        if 'MA_20' in ticker_data.columns:
            ma20 = ticker_data['MA_20'].iloc[-1]
            ma20_signal = "Au-dessus" if current_price > ma20 else "En-dessous"
            indicators_data.append(["MA 20", f"{ma20:.0f}", ma20_signal])
        
        if 'MA_50' in ticker_data.columns:
            ma50 = ticker_data['MA_50'].iloc[-1]
            ma50_signal = "Au-dessus" if current_price > ma50 else "En-dessous"
            indicators_data.append(["MA 50", f"{ma50:.0f}", ma50_signal])
        
        if indicators_data:
            indicators_df = pd.DataFrame(
                indicators_data,
                columns=["Indicateur", "Valeur", "Signal"]
            )
            st.dataframe(indicators_df, use_container_width=True, hide_index=True)
    
    # Sidebar - Informations et contrôles
    st.sidebar.header("📋 Informations")
    st.sidebar.info(f"""
    **Société :** {selected_ticker}
    **Entreprise :** {company_name}
    **Période :** {start_date} à {end_date}
    **Observations :** {len(ticker_data):,}
    **Prix actuel :** {current_price:,.0f} FCFA
    **Sociétés disponibles :** {len(tickers)}
    """)
    
    # Métriques rapides dans la sidebar
    if risk_metrics:
        st.sidebar.header("⚡ Métriques Rapides")
        
        sharpe = risk_metrics['Ratio de Sharpe']
        sharpe_color = "🟢" if sharpe > 1 else ("🟡" if sharpe > 0 else "🔴")
        
        var_95 = risk_metrics['VaR 95%']
        var_color = "🟢" if var_95 > -5 else ("🟡" if var_95 > -10 else "🔴")
        
        st.sidebar.metric("Sharpe Ratio", f"{sharpe:.2f} {sharpe_color}")
        st.sidebar.metric("VaR 95%", f"{var_95:+.1f}% {var_color}")
        st.sidebar.metric("Max Drawdown", f"{risk_metrics['Drawdown Maximum']:+.1f}%")
    
    # Export des données
    st.sidebar.header("💾 Export")
    
    export_data = ticker_data.copy()
    
    csv_data = export_data.to_csv(index=False)
    st.sidebar.download_button(
        label="📥 Télécharger Données CSV",
        data=csv_data,
        file_name=f'BRVM_{selected_ticker}_{company_name.replace(" ", "_")}_{start_date}_to_{end_date}.csv',
        mime='text/csv',
        help="Télécharge les données filtrées avec indicateurs techniques"
    )
    
    if risk_metrics:
        risk_csv = pd.DataFrame([risk_metrics]).to_csv(index=False)
        st.sidebar.download_button(
            label="📊 Télécharger Métriques Risque",
            data=risk_csv,
            file_name=f'BRVM_Risk_{selected_ticker}_{company_name.replace(" ", "_")}_{start_date}_to_{end_date}.csv',
            mime='text/csv',
            help="Télécharge toutes les métriques de gestion des risques"
        )
    
    # Liste des entreprises disponibles
    with st.sidebar.expander("📋 Liste des Entreprises BRVM"):
        st.markdown("### Toutes les entreprises disponibles :")
        for ticker in sorted(COMPANY_NAMES.keys()):
            st.markdown(f"**{ticker}** - {COMPANY_NAMES[ticker]}")
    
    # Aide et documentation
    with st.sidebar.expander("❓ Guide d'Utilisation"):
        st.markdown("""
        ### 📈 **Analyse Technique**
        - **Chandeliers** : Prix OHLC quotidiens
        - **MA 20/50** : Moyennes mobiles de tendance
        - **Volume** : Estimé basé sur la volatilité
        
        ### ⚠️ **Gestion des Risques**
        - **Sharpe** : Rendement/Risque (>1 = bon)
        - **VaR** : Perte maximale probable
        - **Drawdown** : Plus grande perte historique
        - **Beta** : Corrélation avec le marché
        
        ### 🔮 **Prédictions**
        - **Modèle** : Tendance + volatilité historique
        - **Intervalles** : 95% de confiance
        - **Périodes** : 1 semaine, 1 mois, 6 mois
        
        ### 🎯 **Indicateurs**
        - **RSI** : Surachat (>70) / Survente (<30)
        - **MACD** : Croisements de tendance
        - **Bollinger** : Volatilité et extremes
        """)
    
    # Notes importantes
    st.sidebar.header("⚠️ Avertissements")
    st.sidebar.warning("""
    Les prédictions sont basées sur l'analyse technique et les données historiques. 
    Elles ne constituent pas des conseils d'investissement.
    
    **Risques :**
    - Volatilité des marchés émergents
    - Facteurs macroéconomiques
    - Liquidité limitée sur certains titres
    
    """)

if __name__ == "__main__":
    main()