# 1. Import libraries and configure the application
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import json
import html
import base64
import requests
import re
import unicodedata
from PIL import ImageOps
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

st.set_page_config(page_title='BoxOffice AI', page_icon='🎬', layout='wide')
BASE = Path(__file__).resolve().parent

# Apply cinema-inspired styling to the interface
st.markdown("""<style>
[data-testid="stSidebar"] {background: linear-gradient(160deg,#260910,#09090B); border-right:1px solid #59451F;}
h1,h2,h3 {color:#D4AF37 !important;}
[data-testid="stMetric"] {background:#191316; border:1px solid #59451F; border-radius:12px; padding:16px;}
[data-testid="stMetricValue"] {color:#D4AF37;}
[data-testid="stMainBlockContainer"] {max-width:1450px; padding-top:2rem;}
.cinema-hero {background:radial-gradient(ellipse at top,#700D20 0%,#191316 48%,#09090B 100%); border:1px solid #D4AF37; border-radius:16px; padding:85px 32px; min-height:340px; display:flex; flex-direction:column; justify-content:center; margin-bottom:24px; text-align:center;}
.cinema-hero p {color:#FFF4E0; letter-spacing:3px;}
.cinema-hero h1 {font-family:Georgia,serif; font-size:clamp(32px,5vw,60px);}
.poster-placeholder {background:radial-gradient(ellipse at top,#800020,#171216 75%); border:1px solid #59451F; border-radius:10px; aspect-ratio:2/3; display:flex; flex-direction:column; justify-content:center; text-align:center; padding:14px; color:#D4AF37; font-family:Georgia,serif; overflow-wrap:anywhere;}
[data-testid="stButton"] button {border-radius:9px; min-height:44px; transition:filter .15s ease;}
[data-testid="stButton"] button:hover {filter:brightness(1.2);}

.stApp {background:#09090B;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px;}
[data-testid="stImage"] img {border-radius:10px;}
[data-testid="stButton"] button:hover {border-color:#D4AF37; transform:translateY(-1px);}
[data-testid="stSidebar"] button {justify-content:flex-start; text-align:left;}
.cinema-hero h1 {text-shadow:0 3px 18px #000;}
.cinema-hero h2 {color:#FFF4E0 !important; text-shadow:0 2px 10px #000;}

.feature-hero {background-size:cover;background-position:center;border:1px solid #76582b;border-radius:22px;padding:42px 5%;min-height:220px;margin-bottom:24px;display:flex;flex-direction:column;justify-content:center;}
.feature-hero h1 {font-family:Georgia,serif;font-size:clamp(30px,4vw,56px);margin:10px 0;color:#f5d68b!important;}
.feature-hero p {color:#fff4e0;font-size:1.15rem;max-width:65%;line-height:1.6;}
.feature-hero {min-height:290px;box-shadow:0 12px 40px #80002055;}
[data-testid="stAppViewContainer"] {background:radial-gradient(ellipse at top right,#270b16,#09090B 55%);}
[data-testid="stVerticalBlockBorderWrapper"] {background:#171019;border-color:#79572d;}
[data-testid="stSidebar"] button[kind="primary"] {background:#a80c32;}
@media(max-width:700px){.feature-hero p{max-width:100%;}.feature-hero{padding:24px;min-height:220px;}}
.eyebrow {color:#e6bd68;letter-spacing:.22em;font-size:.8rem;font-weight:700;}
.art-card {width:100%;aspect-ratio:16/9;object-fit:cover;border-radius:12px;}
[data-testid="stMetric"] {box-shadow:0 8px 24px #0005;}
[data-testid="stButton"] button {font-weight:600;min-height:46px;}
</style>""", unsafe_allow_html=True)

# 2. Load the saved pipeline and exported results
@st.cache_resource
def load_model():
    return joblib.load(BASE / 'cp2_movie_box_office_model.joblib')

@st.cache_data
def read_csv(name):
    return pd.read_csv(BASE / name)

@st.cache_data
def load_metadata():
    return json.loads((BASE / 'run_metadata.json').read_text(encoding='utf-8'))

try:
    model = load_model()
    df = read_csv('modelling_ready.csv')
    best_model = load_metadata()['selected_model']
    encoder = model.named_steps['preprocessor'].named_transformers_['genre'].named_steps['encode']
    genre_options = sorted(g for g in encoder.get_feature_names_out().tolist() if g != 'unknown')
except Exception as exc:
    st.error(f'Unable to load project resources: {exc}')
    st.stop()

# 3. Validate inputs and generate a prediction
def predict_revenue(year, genres, rating, votes):
    if not all(np.isfinite([year, votes])) or (rating is not None and not np.isfinite(rating)):
        raise ValueError('Inputs must be finite.')
    if not 2000 <= year <= 2024 or int(year) != year:
        raise ValueError('Select a year between 2000 and 2024.')
    if not set(genres).issubset(genre_options):
        raise ValueError('Select at least one valid genre.')
    if (rating is not None and not 0 <= rating <= 10) or votes < 0 or int(votes) != votes:
        raise ValueError('Check rating and vote count.')
    data = pd.DataFrame([{'Year': year, 'Genres': ', '.join(genres) if genres else np.nan,
                          'Rating': rating if votes > 0 and rating is not None else np.nan, 'Vote_Count': votes}])
    value = float(model.predict(data)[0])
    if not np.isfinite(value):
        raise ValueError('The model returned an invalid prediction.')
    return max(0.0, value)

# Create a downloadable cinema ticket using the submitted result
def ticket_png(result):
    image = Image.new('RGB', (1200, 620), '#171216')
    draw = ImageDraw.Draw(image)
    def font(size):
        try:
            return ImageFont.truetype('DejaVuSans.ttf', size)
        except OSError:
            return ImageFont.load_default(size=size)
    draw.rounded_rectangle((24,24,1176,596), radius=28, outline='#D4AF37', width=4)
    draw.rectangle((40,40,1160,125), fill='#800020')
    draw.text((65,62), 'BOXOFFICE AI  |  ADMIT ONE', font=font(36), fill='#FFF4E0')
    draw.text((65,160), str(result['Movie Title'])[:48], font=font(38), fill='#FFF4E0')
    draw.text((65,235), 'ESTIMATED WORLDWIDE REVENUE (USD)', font=font(27), fill='#D4AF37')
    draw.text((65,290), f"${result['Estimated Worldwide Revenue (USD)']:,.0f}", font=font(65), fill='#D4AF37')
    draw.text((65,390), f"{result['Year']}  |  {result['Model']}  |  {result['Vote Count'] if result['Vote Count'] is not None else 'Unknown'} votes", font=font(26), fill='#FFF4E0')
    draw.text((65,450), 'Historical metadata estimate — not a guarantee.', font=font(24), fill='#FFF4E0')
    for i in range(80):
        x=65+i*12
        draw.rectangle((x,510,x+(5 if i%3 else 8),560),fill='#D4AF37')
    output=BytesIO()
    image.save(output,format='PNG')
    return output.getvalue()


def normal_title(value):
    return ''.join(c for c in unicodedata.normalize('NFKD', str(value)).casefold() if c.isalnum())

# Optional movie posters: use a private TMDB API key if configured
@st.cache_data(ttl=86400, show_spinner=False)
def poster_url(title, year, api_key):
    if not api_key:
        return None
    try:
        response = requests.get('https://api.themoviedb.org/3/search/movie', params={'api_key':api_key,'query':title.replace('Episode VII - ', ''),'year':year}, timeout=5)
        response.raise_for_status()
        for movie in response.json().get('results', []):
            if normal_title(movie.get('title','')) in {normal_title(title), normal_title(title.replace('Episode VII - ', ''))} and movie.get('release_date','')[:4] == str(year) and movie.get('poster_path'):
                return 'https://image.tmdb.org/t/p/w342' + movie['poster_path']
    except (requests.RequestException, ValueError):
        pass
    return None

# Find local artwork even if the file extension or capitalisation differs.
def artwork(stem):
    folder = BASE / 'assets'
    if folder.is_dir():
        for path in folder.iterdir():
            if path.stem.casefold() == stem.casefold() and path.suffix.lower() in ('.jpg','.jpeg','.png','.webp'):
                return path
    return None

@st.cache_data(show_spinner=False)
def artwork_bytes(path, size):
    with Image.open(path) as im:
        im = ImageOps.fit(im.convert('RGB'), size)
        out = BytesIO()
        im.save(out, format='JPEG', quality=88)
        return out.getvalue()

def art_uri(stem):
    path = artwork(stem)
    if path:
        return 'data:image/jpeg;base64,' + base64.b64encode(artwork_bytes(str(path),(1600,650))).decode()
    return 'data:image/svg+xml;base64,' + base64.b64encode((BASE/'assets'/f'{stem}.svg').read_bytes()).decode()

def page_banner(stem, eyebrow, title, subtitle):
    st.markdown(f'<div class="feature-hero" style="background-image:linear-gradient(90deg,#09090be8,#09090b30),url({art_uri(stem)})"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)

def get_poster(movie):
    title, year = str(movie['Release Group']), int(movie['Year'])
    try:
        key = st.secrets.get('TMDB_API_KEY', 'c5ae3394985dd525de4e33bcda2d541b')
    except Exception:
        key = ''
    return poster_url(title, year, key)

# Prefer records with available posters; retain all records in the dataset.
def gallery_rows(data, count):
    found = []
    fallback = []
    for _, movie in data.head(max(count, 15)).iterrows():
        if get_poster(movie):
            found.append(movie)
        else:
            fallback.append(movie)
        if len(found) == count:
            break
    return (found + fallback)[:count]

def show_movie(movie):
    title, year = str(movie['Release Group']), int(movie['Year'])
    poster = get_poster(movie)
    if poster:
        st.image(poster, use_container_width=True)
    else:
        st.markdown(f'<div class="poster-placeholder">🎬<br>{html.escape(title)}<br><small>{year}</small></div>', unsafe_allow_html=True)
    st.subheader(title)
    st.caption(str(year))
    st.write(f"${movie['$Worldwide']:,.0f}")

# 4. Create navigation and reusable chart formatting
PAGES = ['Home', 'Box Office Prediction', 'Movie Explorer', 'Movie Analytics', 'Model Performance', 'About the System']
if 'navigation' not in st.session_state:
    st.session_state.navigation = 'Home'

def navigate(destination):
    st.session_state.navigation = destination

def chart(fig):
    fig.update_layout(template='plotly_dark', paper_bgcolor='#09090B', plot_bgcolor='#191316', colorway=['#B91C2C','#D4AF37','#700D20','#FFF4E0','#A67C52'], font_color='#FFF4E0')
    if len(fig.data) == 1:
        trace = fig.data[0]
        if trace.type in ('bar', 'histogram', 'scatter'):
            trace.update(marker_color='#D4AF37')
        if trace.type == 'scatter' and 'lines' in (trace.mode or ''):
            trace.update(line_color='#C8102E')
    st.plotly_chart(fig, use_container_width=True, theme=None)

with st.sidebar:
    st.title('🎬 BoxOffice AI')
    st.caption('Movie Box Office Success Prediction System')
    for label, icon in zip(PAGES, ['⌂','🎟','🎞','📊','🏆','ℹ']):
        st.button(f'{icon}  {label}', key='nav_'+label, on_click=navigate, args=(label,), type='primary' if st.session_state.navigation == label else 'secondary', use_container_width=True)
    page = st.session_state.navigation
    st.divider()
    st.caption('Capstone Project 2 · Sunway University')
    st.caption('Information Systems (Data Analytics)')

# 5. Home page — cinematic introduction and navigation
if page == 'Home':
    page_banner('banner','★ LIGHTS. CAMERA. PREDICTION. ★','BOXOFFICE AI','Every movie has a story. Every story has a number. Discover the intelligence behind the silver screen.')
    a,b=st.columns(2)
    a.button('Start predicting', on_click=navigate, args=('Box Office Prediction',), type='primary', use_container_width=True)
    b.button('Explore movies', on_click=navigate, args=('Movie Explorer',), use_container_width=True)
    for col,label,value in zip(st.columns(4), ['Movie records','Years of cinema','Regression models','Selected model'], [f'{len(df):,}','25','4',best_model]):
        col.metric(label,value)
    st.header('Choose your experience')
    st.write('Discover historical movies, generate a revenue estimate, or explore the data behind the big screen.')
    for col,title,description,image in zip(st.columns(3), ['Box Office Prediction','Movie Explorer','Movie Analytics'], ['Create a movie scenario','Discover historical movies','Explore revenue trends and audience insights'], ['prediction.jpg','explorer.jpg','analytics.jpg']):
        with col:
            with st.container(border=True):
                st.markdown(f'<img class="art-card" src="{art_uri(Path(image).stem)}" alt="{html.escape(title)} illustration">',unsafe_allow_html=True)
                st.subheader(title)
                st.write(description)
                st.button('Explore '+title,on_click=navigate,args=(title,))
    st.header('Box office hall of fame')
    for col,(_,movie) in zip(st.columns(5),enumerate(gallery_rows(df[~((df['Year']==2015)&df['Release Group'].str.contains('Force Awakens',case=False,na=False))].sort_values('$Worldwide', ascending=False), 5))):
        with col:
            with st.container(border=True):
                show_movie(movie)
    st.caption('Featured high-grossing movies with available posters; the full ranking remains in Movie Explorer.')

# 6. Prediction page
elif page == 'Box Office Prediction':
    page_banner('prediction','01 / THE PREDICTION STUDIO','Find your movie','Search by title, genre or year. Your movie details are loaded automatically.')
    movies = df.sort_values(['Release Group','Year']).reset_index(drop=True)
    labels = {i: f"{r['Release Group']} ({int(r['Year'])})" for i,r in movies.iterrows()}
    mode = st.radio('Prediction mode',['Find an existing movie','Create a custom scenario'],horizontal=True,key='prediction_mode',on_change=lambda: st.session_state.pop('prediction_result',None))
    selected_movie = None
    if mode == 'Find an existing movie':
        a,b = st.columns(2)
        filter_year = a.selectbox('Filter by release year (optional)',[None]+list(range(2024,1999,-1)),format_func=lambda x:'All years' if x is None else str(x))
        filter_genres = b.multiselect('Filter by genre (optional)',genre_options,format_func=str.title)
        candidates = movies
        if filter_year is not None: candidates = candidates[candidates.Year==filter_year]
        if filter_genres:
            candidates = candidates[candidates.Genres.fillna('').str.lower().str.split(r'[,;|]').apply(lambda gs:set(filter_genres).issubset({g.strip() for g in gs}))]
        st.caption(f'{len(candidates):,} matching movie records. Type a title in the dropdown to search.')
        # Reset an old selection if the filters exclude it.
        if st.session_state.get('movie_lookup') not in candidates.index:
            st.session_state.pop('movie_lookup',None)
        if candidates.empty:
            st.info('No movies match these filters. Try another year or genre.')
        selected_movie = st.selectbox('Search and select a movie',list(candidates.index),index=None,placeholder='Type a movie title, e.g. Transformers',format_func=lambda i:labels[i],key='movie_lookup',on_change=lambda: st.session_state.pop('prediction_result',None))
        if selected_movie is not None:
            r=movies.loc[selected_movie]
            title=str(r['Release Group']); year=int(r.Year)
            genres=[g.strip().lower() for g in re.split(r'[,;|]',str(r.Genres)) if g.strip().lower() in genre_options]
            rating=float(r.Rating) if pd.notna(r.Rating) else None
            votes=int(r.Vote_Count) if pd.notna(r.Vote_Count) else None
            a,b=st.columns([1,3])
            with a: show_movie(r)
            with b:
                st.subheader('Movie details loaded from dataset')
                st.write('**Genres:** '+(', '.join(g.title() for g in genres) or 'Not available'))
                x,y,z=st.columns(3); x.metric('Release year',year); y.metric('Audience rating',f'{rating:.2f}/10' if rating is not None else 'Missing'); z.metric('Audience votes',f'{votes:,}' if votes is not None else 'Missing')
                st.caption('Historical attributes are used exactly as recorded. Missing values are handled by the trained preprocessing pipeline.')
                submitted=st.button('Predict worldwide revenue',type='primary',use_container_width=True)
        else:
            submitted=False
            st.info('Select a matching movie to load its details.')
    else:
        with st.form('custom_prediction'):
            title=st.text_input('Movie title (optional)')
            a,b=st.columns(2); year=a.selectbox('Release year',list(range(2024,1999,-1))); genres=b.multiselect('Movie genres',genre_options,format_func=str.title)
            rating=st.number_input('Audience rating',0.0,10.0,7.0,step=0.1); votes=st.number_input('Audience votes',min_value=0,value=1000,step=1)
            submitted=st.form_submit_button('Predict worldwide revenue',type='primary')
    if submitted:
        try:
            if mode=='Create a custom scenario' and not genres: raise ValueError('Select at least one genre.')
            if selected_movie is not None:
                # Use original cleaned attributes, including missing values, without inventing defaults.
                frame=pd.DataFrame([movies.loc[selected_movie, ['Year','Genres','Rating','Vote_Count']].to_dict()])
                if votes == 0: frame.loc[0,'Rating']=np.nan
                value=float(model.predict(frame)[0])
                if not np.isfinite(value): raise ValueError('The model returned an invalid prediction.')
                value=max(0.0,value)
            else: value=predict_revenue(year,genres,rating,votes)
            result={'Movie Title':title or 'Untitled Movie','Year':year,'Genres':', '.join(genres),'Rating':rating if votes!=0 else None,'Vote Count':votes,'Estimated Worldwide Revenue (USD)':value,'Model':best_model}
            st.session_state.prediction_result=result; st.session_state.setdefault('history',[]).append(result.copy())
            st.session_state.result_poster=get_poster(movies.loc[selected_movie]) if selected_movie is not None else (get_poster({'Release Group':title,'Year':year}) if title else None)
        except Exception as exc:
            st.session_state.pop('prediction_result',None); st.error(f'Prediction unsuccessful: {exc}')
    if 'prediction_result' in st.session_state:
        result=st.session_state.prediction_result
        st.subheader('Your latest prediction ticket')
        a,b=st.columns([1,2])
        with a:
            if st.session_state.get('result_poster'): st.image(st.session_state.result_poster,use_container_width=True)
            else: st.markdown(f'<div class="poster-placeholder">🎬<br>{html.escape(result["Movie Title"])}</div>',unsafe_allow_html=True)
        with b:
            st.markdown(f'<div class="cinema-hero" style="padding:30px;min-height:240px"><p>ADMIT ONE · BOXOFFICE AI</p><h2>{html.escape(result["Movie Title"])}</h2><p>ESTIMATED WORLDWIDE REVENUE</p><h1>${result["Estimated Worldwide Revenue (USD)"]:,.0f}</h1><p>{html.escape(best_model)}</p></div>',unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([result]),hide_index=True)
            st.download_button('Download prediction CSV',pd.DataFrame([result]).to_csv(index=False),'prediction.csv')
            st.download_button('Download cinema ticket',ticket_png(result),'ticket.png','image/png')
        if st.button('Clear latest result'): st.session_state.pop('prediction_result',None); st.rerun()
    with st.expander('Session prediction history'):
        history=pd.DataFrame(st.session_state.get('history',[]))
        if not history.empty: st.dataframe(history,hide_index=True); st.download_button('Download history',history.to_csv(index=False),'history.csv')
        else: st.caption('No predictions yet.')
    st.warning('Historical metadata-based estimate, not a guaranteed pre-release forecast or profitability estimate.')

# 7. Movie Explorer — search and filter historical records
elif page == 'Movie Explorer':
    page_banner('explorer','02 / THE MOVIE ARCHIVE','Discover cinema','Search, filter and explore 25 years of box office history.')
    query=st.text_input('Search movie title')
    a,b,c=st.columns(3)
    years=a.slider('Release years',2000,2024,(2000,2024))
    selected=b.multiselect('Genres',genre_options,format_func=str.title)
    rating=c.slider('Minimum rating',0.0,10.0,0.0)
    d=df[df.Year.between(*years)].copy()
    if query: d=d[d['Release Group'].astype(str).str.contains(query,case=False,regex=False,na=False)]
    if selected:
        d=d[d.Genres.fillna('').str.lower().str.split(r'[,;|]').apply(lambda gs: bool(set(g.strip() for g in gs)&set(selected)))]
    if rating>0: d=d[d.Rating>=rating]
    minimum=st.number_input('Minimum worldwide revenue (USD)',min_value=0,value=0,step=1000000)
    d=d[d['$Worldwide']>=minimum]
    sort=st.selectbox('Sort movies by',['$Worldwide','Rating','Vote_Count','Year'])
    d=d.sort_values(sort,ascending=False)
    st.metric('Matching records',len(d))
    st.subheader('Featured results')
    for col,(_,movie) in zip(st.columns(4),enumerate(gallery_rows(d, 4))):
        with col:
            with st.container(border=True):
                show_movie(movie)
                st.caption(str(movie.Genres))
    st.dataframe(d[['Release Group','Year','Genres','Rating','Vote_Count','$Worldwide']],hide_index=True)
    st.download_button('Download filtered records',d.to_csv(index=False),'movies.csv')

# 8. Historical movie analytics page
elif page == 'Movie Analytics':
    page_banner('analytics','03 / THE NUMBERS BEHIND CINEMA','Movie Analytics','Explore revenue trends, genres and audience behaviour.')
    st.caption('Explore the numbers behind the silver screen. Filter the data and discover historical trends.')
    years = st.slider('Release year range',2000,2024,(2000,2024))
    d = df[df['Year'].between(*years)].copy()
    selected = st.multiselect('Filter by genre', genre_options, format_func=str.title)
    minimum_rating = st.slider('Minimum audience rating', 0.0, 10.0, 0.0)
    if selected:
        d = d[d.Genres.fillna('').str.lower().str.split(r'[,;|]').apply(lambda gs: bool(set(g.strip() for g in gs) & set(selected)))]
    if minimum_rating > 0:
        d = d[d.Rating >= minimum_rating]
    if d.empty:
        st.warning('No records match the selected years.')
        st.stop()
    a,b,c = st.columns(3)
    a.metric('Movie records',f'{len(d):,}')
    b.metric('Median revenue',f"${d['$Worldwide'].median():,.0f}")
    c.metric('Highest revenue',f"${d['$Worldwide'].max():,.0f}")
    revenue_tab, genre_tab, audience_tab = st.tabs(['Revenue Trends','Genre Analysis','Audience Behaviour'])
    with revenue_tab:
        a,b = st.columns(2)
        with a:
            chart(px.histogram(d,x='$Worldwide',nbins=40,title='Worldwide Revenue Distribution'))
        with b:
            annual = d.groupby('Year',as_index=False)['$Worldwide'].median()
            chart(px.line(annual,x='Year',y='$Worldwide',markers=True,title='Median Worldwide Revenue by Year'))
        # Separate multi-genre movies before counting genres
        g = d.assign(Genre=d['Genres'].fillna('Unknown').str.split(r'[,;|]')).explode('Genre')
        g['Genre'] = g['Genre'].str.strip().str.title()
        g = g[~g['Genre'].isin(['','Unknown'])]
        counts = g['Genre'].value_counts().head(15).rename_axis('Genre').reset_index(name='Movie Count')
        medians = g[g['Genre'].isin(counts['Genre'])].groupby('Genre',as_index=False)['$Worldwide'].median().sort_values('$Worldwide')
    with genre_tab:
        a,b = st.columns(2)
        with a:
            chart(px.bar(counts.sort_values('Movie Count'),x='Movie Count',y='Genre',orientation='h',title='Most Frequent Movie Genres'))
        with b:
            chart(px.bar(medians,x='$Worldwide',y='Genre',orientation='h',title='Median Revenue by Popular Genre'))
    with audience_tab:
        a,b = st.columns(2)
        with a:
            chart(px.scatter(d,x='Rating',y='$Worldwide',hover_name='Release Group',title='Audience Rating vs Worldwide Revenue'))
        with b:
            chart(px.scatter(d,x='Vote_Count',y='$Worldwide',hover_name='Release Group',title='Audience Vote Count vs Worldwide Revenue'))
    st.subheader('Historical Movie Records')
    search = st.text_input('Search movie title')
    if search:
        d = d[d['Release Group'].astype(str).str.contains(search,case=False,regex=False,na=False)]
    st.dataframe(d[['Release Group','Year','Genres','Rating','Vote_Count','$Worldwide']],hide_index=True)

    st.download_button('Download filtered analytics data', d.to_csv(index=False), 'analytics.csv')

# 9. Model performance page
elif page == 'Model Performance':
    page_banner('performance','04 / THE SCIENCE BEHIND THE SCREEN','Model Performance','Understand how the regression models were evaluated.')
    st.markdown(f'<div class="cinema-hero"><p>SELECTED REGRESSION MODEL</p><h1>{html.escape(best_model)}</h1><p>Selected using grouped cross-validation</p></div>',unsafe_allow_html=True)
    test = read_csv('final_test_metrics.csv')
    baseline = read_csv('baseline_test_metrics.csv')
    comparison = read_csv('optimized_comparison.csv')
    pred = read_csv('test_predictions.csv')
    imp = read_csv('feature_importance.csv')
    exp = read_csv('feature_experiments.csv')
    st.subheader('Independent Test Set Performance — Raw Predictions')
    st.write('These results show how closely the selected model estimated revenue on held-out movie records. Lower error is better.')
    a,b,c = st.columns(3)
    a.metric('MAE',f"${test['MAE'].iloc[0]:,.0f}")
    b.metric('RMSE',f"${test['RMSE'].iloc[0]:,.0f}")
    c.metric('R²',f"{test['R2'].iloc[0]:.4f}")
    st.caption('MAE is average absolute error; RMSE emphasises larger errors; R² measures explained variance, not percentage accuracy.')
    st.dataframe(pd.concat([test,baseline],ignore_index=True),hide_index=True)
    base_rmse = float(baseline['RMSE'].iloc[0])
    if base_rmse > 0:
        st.metric('RMSE reduction vs median baseline', f"{100*(1-float(test['RMSE'].iloc[0])/base_rmse):.2f}%")
    with st.expander('User-facing non-negative prediction metrics'):
        st.dataframe(read_csv('display_policy_metrics.csv'),hide_index=True)
    st.subheader('Grouped Cross-Validation Comparison')
    metric = st.selectbox('Evaluation metric',['CV RMSE','CV MAE','CV R2'])
    chart(px.bar(comparison,x='Model',y=metric,color='Model',color_discrete_sequence=['#B91C2C','#D4AF37','#700D20','#FFF4E0','#A67C52'],title=f'Model Comparison: {metric}'))
    st.dataframe(comparison,hide_index=True)
    st.caption('Lower MAE and RMSE are better; higher R² is generally better. Model selection uses cross-validation, not the independent test set.')
    a,b = st.columns(2)
    with a:
        fig = px.scatter(pred,x='Actual',y='Predicted',hover_name='Movie',title='Actual vs Predicted Worldwide Revenue')
        low = min(0,pred['Actual'].min(),pred['Predicted'].min())
        high = max(pred['Actual'].max(),pred['Predicted'].max())
        fig.add_shape(type='line',x0=low,y0=low,x1=high,y1=high,line=dict(dash='dash',color='#D4AF37'))
        chart(fig)
    with b:
        chart(px.bar(imp,x='Importance',y='Feature',error_x='SD',orientation='h',title='Permutation Feature Importance'))
    chart(px.histogram(pred,x='Residual',nbins=35,title='Distribution of Prediction Residuals'))
    chart(px.bar(exp,x='Features',y='CV RMSE',title='Feature Contribution Experiment'))
    st.caption('Permutation importance indicates predictive contribution, not causality.')

# 10. About page
elif page == 'About the System':
    page_banner('about','05 / BEHIND THE SCREEN','About BoxOffice AI','Research, analytics and machine learning meet cinema.')
    st.header('Research Aim')
    st.write('To develop a machine learning-based movie box office success prediction system using historical movie data to estimate worldwide box office revenue and support data-driven decision-making within the entertainment industry.')
    st.header('Research Objectives')
    st.markdown('1. Determine and evaluate factors influencing movie box office success.\n2. Create regression models to predict worldwide box office revenue.\n3. Compare and assess the performance of the regression models.')
    st.header('Dataset and Methodology')
    st.write(f'Enhanced Box Office Data (2000–2024), Kaggle. Processed records: {len(df):,}.')
    st.write('Predictors: release year, genres, audience rating and vote count. Four regression models and a median baseline were compared using grouped cross-validation. The selected regression model was evaluated on a held-out test set.')
    st.header('Limitations')
    st.markdown('- Historical data from 2000–2024.\n- Budget, marketing expenditure and actor popularity are not predictors.\n- Audience metadata is generally available after audience exposure.\n- Revenue is not profitability. Predictions are estimates, not guarantees.')
    st.header('How it works')
    st.write('Follow the journey from historical movie records to a trained prediction model.')
    for col, (n, label) in zip(st.columns(3), [('01','Historical data'),('02','Preprocessing'),('03','Model training')]):
        col.metric(label,n)
    for col, (n, label) in zip(st.columns(3), [('04','Grouped validation'),('05','Selected model'),('06','Website')]):
        col.metric(label,n)
    with st.expander('Can I predict a future release?'):
        st.write('The model is limited to 2000–2024 and uses audience metadata. It is not a pre-release forecast.')
    st.header('Technologies')
    st.write('Google Colab, Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib, Plotly, GitHub and Streamlit.')

# 11. Display a common footer
st.divider()
st.caption('BoxOffice AI | Capstone Project 2 | Academic and research purposes')
st.caption('This product uses the TMDB API but is not endorsed or certified by TMDB. Poster availability depends on matching and API configuration.')
