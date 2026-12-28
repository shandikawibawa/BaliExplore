"""Streamlit frontend for the BaliExplore cultural heritage search engine."""

from __future__ import annotations

import html

import streamlit as st

from ir_engine import BaliExploreSearch, Document, corpus_fingerprint


ALL_CATEGORIES = "Semua Kategori"
MAX_SEARCH_RESULTS = 10

CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "Adat dan Tradisi Bali": (
        "Pertunjukan sakral Calonarang, Hari Raya Nyepi, upacara Ngaben, dan tradisi Mekepung Jembrana."
    ),
    "Seni dan Budaya": (
        "Tari Kecak Uluwatu, Gamelan Gong Kebyar, seni lukis Wayang Kamasan, dan Tari Barong Ket."
    ),
    "Sejarah dan Arsitektur": (
        "Sistem irigasi Subak, pedoman Asta Kosala Kosali, Pura Agung Besakih, dan Puri Agung Klungkung."
    ),
    "Pakaian dan Kerajinan": (
        "Kain Tenun Endek, Kain Gringsing Tenganan, busana adat Payas Agung, dan perak Desa Celuk."
    ),
    "Sastra dan Pengetahuan Lokal": (
        "Naskah lontar Bali, Lontar Usada pengobatan, kalender Saka Wariga, dan Kakawin Ramayana."
    ),
}


@st.cache_resource(show_spinner="Membaca dan mengindeks koleksi PDF...")
def get_search_engine(fingerprint: str) -> BaliExploreSearch:
    _ = fingerprint
    return BaliExploreSearch()


def _reset_search() -> None:
    st.session_state.active_query = ""
    st.session_state.query_input = ""
    st.session_state.selected_category = ALL_CATEGORIES


def _format_snippet(text: str, max_length: int = 360) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_length:
        return compact
    return compact[: max_length - 3].rsplit(" ", 1)[0] + "..."


def _render_document_card(
    document: Document,
    badge_text: str,
    meta_prefix: str,
    download_key: str,
) -> None:
    snippet = _format_snippet(document.text) or "Tidak tersedia cuplikan teks untuk dokumen ini."
    st.markdown(
        f'<article class="be-result">'
        f'<span class="be-score">{html.escape(badge_text)}</span>'
        f'<div class="be-result-meta">{html.escape(meta_prefix)}</div>'
        f"<h3>{html.escape(document.title)}</h3>"
        f"<p>{html.escape(snippet)}</p>"
        f'<div class="be-result-meta">Sumber: {html.escape(document.source)}</div>'
        f"</article>",
        unsafe_allow_html=True,
    )
    try:
        pdf_bytes = document.path.read_bytes()
    except OSError:
        st.caption(f"File PDF {document.filename} tidak tersedia untuk diunduh.")
        return

    st.download_button(
        "Unduh PDF asli",
        data=pdf_bytes,
        file_name=document.filename,
        mime="application/pdf",
        key=download_key,
    )


st.set_page_config(
    page_title="BaliExplore | Pencarian Warisan Budaya",
    page_icon="🏛",
    layout="wide",
)

st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Fraunces:opsz,wght@5..144,500;5..144,600&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <style>
    :root { --primary:#7f4400; --secondary:#2d5d7b; --background:#fdf9ef; --surface-low:#f8f1e3;
      --outline:#867467; --outline-soft:#d8c2b3; --text:#211a15; --muted:#534438; }
    html, body, [class*="css"] { font-family:"Inter",sans-serif; }
    .stApp { background:var(--background); color:var(--text); }
    [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] { background:transparent; }
    #MainMenu, footer { visibility:hidden; }
    .block-container { max-width:1180px; padding:0 2rem 3rem; }
    .be-header { height:80px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--outline-soft);margin-bottom:42px; }
    .be-brand { display:flex;align-items:center;gap:10px;color:var(--text); }
    .be-brand-icon { width:40px;height:40px;border-radius:50%;background:var(--primary);color:white;display:grid;place-items:center;font-size:20px; }
    .be-brand-name { font-family:"Fraunces",serif;font-size:20px;font-weight:600;line-height:1; }
    .be-brand-sub { color:var(--muted);font-size:12px;margin-top:5px; }
    .be-nav { display:flex;gap:28px;align-items:center;font-size:14px;font-weight:600; }
    .be-nav span { color:var(--primary);padding:29px 0 27px;border-bottom:2px solid var(--primary); }
    .be-hero { max-width:960px;margin:0 auto 36px;text-align:center; }
    .be-hero h1 { font-family:"Fraunces",serif;font-size:48px;line-height:1.12;letter-spacing:-.5px;margin:18px 0 12px;font-weight:600; }
    .be-hero p { color:var(--muted);font-size:16px;line-height:1.65;max-width:760px;margin:0 auto 20px; }
    [data-testid="stForm"] { border:0;padding:0;background:transparent; }
    [data-testid="stTextInput"] input { height:56px;border:1px solid var(--outline-soft)!important;border-radius:12px!important;background:white!important;padding-left:18px!important; }
    [data-testid="stFormSubmitButton"] button { height:56px;border-radius:12px!important;background:var(--primary)!important;color:white!important;border:1px solid var(--primary)!important;font-weight:600!important; }
    .be-section-title { display:flex;justify-content:space-between;align-items:end;border-bottom:1px solid var(--outline-soft);padding-bottom:15px;margin:40px 0 20px; }
    .be-section-title h2 { font-family:"Fraunces",serif;font-size:24px;margin:0 0 4px; }
    .be-section-title p { color:var(--muted);font-size:14px;margin:0; }
    .be-card { min-height:165px;background:white;border:1px solid var(--outline-soft);border-radius:12px;padding:20px;display:flex;flex-direction:column;justify-content:space-between;margin-bottom:8px; }
    .be-card h3 { font-family:"Fraunces",serif;font-size:18px;margin:0 0 8px;color:var(--text); }
    .be-card p { color:var(--muted);font-size:13px;line-height:1.55;margin:0 0 12px; }
    .be-card-count { color:var(--secondary);font:500 12px "DM Mono",monospace; }
    .be-footer { border-top:1px solid var(--outline-soft);margin-top:48px;padding:22px 0 0;display:flex;justify-content:space-between;color:var(--muted);font-size:13px; }
    .be-results-head { border-bottom:1px solid var(--outline-soft);padding:24px 0 16px;margin-bottom:18px; }
    .be-results-head h2 { font-family:"Fraunces",serif;font-size:28px;margin:0 0 6px; }
    .be-results-head p { color:var(--muted);margin:0;font-size:14px; }
    .be-result { background:white;border:1px solid var(--outline-soft);border-radius:12px;padding:22px;margin-bottom:10px; }
    .be-result-meta { color:var(--secondary);font-size:12px;font-weight:600; }
    .be-result h3 { font-family:"Fraunces",serif;font-size:21px;margin:6px 0 8px; }
    .be-result p { color:var(--muted);font-size:14px;line-height:1.6;margin:0 0 14px; }
    .be-score { float:right;background:#d2ede5;color:#144236;border-radius:999px;padding:5px 10px;font:500 12px "DM Mono",monospace; }
    @media (max-width:800px) { .block-container{padding-left:1rem;padding-right:1rem}.be-nav{display:none}.be-header{margin-bottom:28px}.be-hero h1{font-size:34px}.be-footer{flex-direction:column;gap:8px} }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    search_engine = get_search_engine(corpus_fingerprint())
except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
    st.error(f"Gagal menyiapkan mesin pencari: {exc}")
    st.stop()

category_counts = search_engine.category_counts()
category_options: list[str] = [ALL_CATEGORIES, *category_counts.keys()]

if "active_query" not in st.session_state:
    st.session_state.active_query = ""
if "query_input" not in st.session_state:
    st.session_state.query_input = ""
if "selected_category" not in st.session_state:
    st.session_state.selected_category = ALL_CATEGORIES

st.markdown(
    """
    <header class="be-header">
      <div class="be-brand">
        <div class="be-brand-icon">🏛</div>
        <div>
          <div class="be-brand-name">BaliExplore</div>
          <div class="be-brand-sub">Arsip Budaya &amp; Document Retrieval</div>
        </div>
      </div>
      <nav class="be-nav" aria-label="Navigasi utama"><span>Jelajah Dokumen</span></nav>
    </header>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="be-hero">
      <h1>Temukan Pengetahuan<br>Warisan Budaya Bali</h1>
      <p>Mesin pencari berbasis Document Retrieval dengan TF-IDF dan Cosine Similarity untuk menelusuri naskah lontar, upacara adat, seni pertunjukan, kriya, dan arsitektur tradisional Bali.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.form("search_form"):
    search_columns = st.columns([4, 2, 1.3], gap="small")
    with search_columns[0]:
        query = st.text_input(
            "Cari dokumen",
            key="query_input",
            placeholder="Coba ketik 'Upacara Ngaben', 'Sistem Subak', atau 'Kain Gringsing'...",
            label_visibility="collapsed",
        )
    with search_columns[1]:
        chosen_category = st.selectbox(
            "Filter kategori",
            options=category_options,
            index=category_options.index(st.session_state.selected_category)
            if st.session_state.selected_category in category_options
            else 0,
            label_visibility="collapsed",
        )
    with search_columns[2]:
        submitted = st.form_submit_button("Cari Dokumen", use_container_width=True)

if submitted:
    st.session_state.active_query = query.strip()
    st.session_state.selected_category = chosen_category

active_query = st.session_state.active_query
selected_category = st.session_state.selected_category
category_filter = None if selected_category == ALL_CATEGORIES else selected_category

if active_query or category_filter is not None:
    st.button("Reset pencarian & kategori", on_click=_reset_search)

if active_query:
    results = search_engine.search(active_query, category=category_filter)
    shown_results = results[:MAX_SEARCH_RESULTS]
    st.markdown(
        f'<section class="be-results-head" id="jelajah">'
        f"<h2>Hasil Pencarian: &ldquo;{html.escape(active_query)}&rdquo;</h2>"
        f"</section>",
        unsafe_allow_html=True,
    )
    if not results:
        st.info("Tidak ditemukan dokumen relevan. Coba ubah kata kunci atau pilih Semua Kategori.")
    for rank, result in enumerate(shown_results, start=1):
        document = result.document
        _render_document_card(
            document=document,
            badge_text=f"Relevansi {result.score:.2f}",
            meta_prefix=f"{document.category} • Peringkat #{rank} • {document.doc_id}",
            download_key=f"download-search-{document.doc_id}",
        )
elif category_filter is not None:
    category_docs = search_engine.documents_by_category(category_filter)
    st.markdown(
        f'<section class="be-results-head" id="kategori">'
        f"<h2>Kategori: {html.escape(category_filter)}</h2>"
        f"<p>Menampilkan {len(category_docs)} dokumen dalam kategori ini</p>"
        f"</section>",
        unsafe_allow_html=True,
    )
    for document in category_docs:
        _render_document_card(
            document=document,
            badge_text=document.doc_id,
            meta_prefix=document.category,
            download_key=f"download-cat-{document.doc_id}",
        )
else:
    st.markdown(
        '<section class="be-section-title" id="arsip">'
        "<div><h2>Kategori Arsip Budaya</h2>"
        "<p>Seluruh kategori diambil langsung dari koleksi PDF dan metadata.json yang terindeks.</p>"
        "</div></section>",
        unsafe_allow_html=True,
    )
    categories_list = list(category_counts.items())
    for row_start in range(0, len(categories_list), 3):
        row_items = categories_list[row_start : row_start + 3]
        columns = st.columns(3, gap="medium")
        for col, (cat_name, doc_count) in zip(columns, row_items):
            description = CATEGORY_DESCRIPTIONS.get(
                cat_name,
                "Koleksi dokumen warisan budaya Bali yang terindeks dalam arsip.",
            )
            with col:
                st.markdown(
                    f'<div class="be-card">'
                    f"<div><h3>{html.escape(cat_name)}</h3><p>{html.escape(description)}</p></div>"
                    f'<span class="be-card-count">{doc_count} dokumen</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if st.button(f"Lihat {cat_name}", key=f"browse-{cat_name}", use_container_width=True):
                    st.session_state.selected_category = cat_name
                    st.rerun()

st.markdown(
    f'<footer class="be-footer">'
    f"<span>BaliExplore — Mesin Pencari Warisan Budaya Bali (TF-IDF &amp; Cosine Similarity)</span>"
    f"<span>{len(search_engine.documents)} dokumen • {len(search_engine.inverted_index)} term unik terindeks</span>"
    f"</footer>",
    unsafe_allow_html=True,
)
