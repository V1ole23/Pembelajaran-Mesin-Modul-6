import streamlit as st

st.set_page_config(
    page_title="Streamlit Test",
    layout="wide"
)

st.title("Streamlit Berhasil Berjalan!")
st.write("Ini adalah pengujian dashboard sederhana.")

st.success("Frontend Streamlit berhasil dirender.")

if st.button("Tes Tombol"):
    st.info("Tombol berhasil dijalankan.")
