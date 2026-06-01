import streamlit as st
from recommender import (load_data, build_content_model, build_collab_model,
                         content_recommend, collab_recommend, hybrid_recommend)

st.set_page_config(page_title="🎥 Movie Recommender", layout="centered")

@st.cache_resource
def load_models():
    movies, ratings = load_data()
    content_sim = build_content_model(movies)
    collab_sim, collab_ids = build_collab_model(ratings)
    return movies, content_sim, collab_sim, collab_ids

movies, content_sim, collab_sim, collab_ids = load_models()

st.title("🎥 Movie Recommendation System")
st.caption(f"{len(movies)} movies · {collab_ids.__len__()} rated movies")

with st.expander("Browse all movies"):
    st.dataframe(movies[["movie_id", "title", "genres", "mood"]], use_container_width=True)

title = st.text_input("Enter a movie title you like:")
method = st.radio("Recommendation method:", ["Hybrid (Best)", "Content-Based", "Collaborative"], horizontal=True)

if st.button("Get Recommendations") and title.strip():
    label_map = {"Hybrid (Best)": "Hybrid", "Content-Based": "Content-Based", "Collaborative": "Collaborative"}

    if method == "Hybrid (Best)":
        matched, results = hybrid_recommend(title, movies, content_sim, collab_sim, collab_ids)
    elif method == "Content-Based":
        matched, results = content_recommend(title, movies, content_sim)
    else:
        matched, results = collab_recommend(title, movies, collab_sim, collab_ids)
        if results is None and matched:
            st.info(f"No collaborative data for '{matched}', falling back to content-based.")
            _, results = content_recommend(matched, movies, content_sim)

    if not matched:
        st.warning(results)
    elif isinstance(results, str):
        st.warning(results)
    elif not results:
        st.warning("Not enough data to generate recommendations.")
    else:
        st.success(f"Because you liked **{matched}** ({label_map[method]}):")
        for i, (rec_title, score) in enumerate(results, 1):
            col1, col2 = st.columns([4, 1])
            col1.write(f"{i}. {rec_title}")
            col2.progress(score, text=f"{score:.3f}")
