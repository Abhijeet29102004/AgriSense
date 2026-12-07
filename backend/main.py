import os
import glob
import sqlite3
import pandas as pd
import httpx
import re
from fastapi import FastAPI, Form
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.document_loaders import PyPDFLoader
from deep_translator import GoogleTranslator
from geopy.distance import geodesic
from sqlalchemy import select, text
from auth import router as auth_router
from user_history import router as user_history_router
from config import APP_DATA_DIR, BASE_DIR, FRONTEND_ORIGINS, require_environment
from database import Message, SessionLocal, engine, initialize_database
from vector_store import is_ready as pgvector_ready, search_chunks

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def validate_configuration() -> None:
    require_environment("GROQ_API_KEY", "WEATHERBIT_KEY", "OPENCAGE_KEY", "JWT_SECRET")
    if os.getenv("ENVIRONMENT") == "production":
        require_environment("DATABASE_URL")
    initialize_database()


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(auth_router)
app.include_router(user_history_router)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = Chroma(collection_name="knowledge_base", embedding_function=embedding_model, persist_directory=str(APP_DATA_DIR / "chroma_db"))
db_seeds = Chroma(collection_name="seed_db", embedding_function=embedding_model, persist_directory=str(APP_DATA_DIR / "chroma_seeds"))
db_states = Chroma(collection_name="state_db", embedding_function=embedding_model, persist_directory=str(APP_DATA_DIR / "chroma_states"))
db_custom = Chroma(collection_name="custom_db", embedding_function=embedding_model, persist_directory=str(APP_DATA_DIR / "chroma_custom"))

# ================= INGESTION FUNCTIONS =================

def ingest_all_csvs(folder_path=BASE_DIR / "data_csv", chunk_size=500):
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            for start_idx in range(0, len(df), chunk_size):
                chunk_rows = df.iloc[start_idx: start_idx + chunk_size]
                chunk_texts = [" | ".join([f"{col}: {row[col]}" for col in chunk_rows.columns]) for _, row in chunk_rows.iterrows()]
                # Add each batch immediately to avoid large memory usage
                db.add_texts(["\n".join(chunk_texts)])
        except Exception as e:
            print(f"Error ingesting {csv_file}: {e}")
    db.persist()



def ingest_pdfs(folder_path=BASE_DIR / "data_pdf"):
    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    for pdf_file in pdf_files:
        try:
            loader = PyPDFLoader(pdf_file)
            documents = loader.load()
            texts = [doc.page_content for doc in documents]
            db_seeds.add_texts(texts)
        except Exception as e:
            print(f"Error ingesting {pdf_file}: {e}")
    db_seeds.persist()

def ingest_seed_csvs(folder_path=BASE_DIR / "data_pdf", chunk_size=5):
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            new_texts = []
            for start_idx in range(0, len(df), chunk_size):
                chunk_rows = df.iloc[start_idx: start_idx + chunk_size]
                chunk_texts = [
                    " | ".join([f"{col}: {row[col]}" for col in chunk_rows.columns])
                    for _, row in chunk_rows.iterrows()
                ]
                new_texts.append("\n".join(chunk_texts))
            db_seeds.add_texts(new_texts)
        except Exception as e:
            print(f"Error ingesting seed CSV {csv_file}: {e}")
    db_seeds.persist()

def ingest_state_txts(folder_path=BASE_DIR / "data_states"):
    txt_files = glob.glob(os.path.join(folder_path, "*.txt"))
    for txt_file in txt_files:
        try:
            state_name = os.path.basename(txt_file).replace(".txt", "")
            with open(txt_file, "r", encoding="utf-8") as f:
                content = f.read()
            db_states.add_texts([content], metadatas=[{"state": state_name}])
        except Exception as e:
            print(f"Error ingesting {txt_file}: {e}")
    db_states.persist()

# # Dynamically build the absolute path for the DB file
db_file_path = APP_DATA_DIR / "agri_market.db"

def ingest_sqlite_db(db_path, table_name, chunk_size=500):
    try:
        conn = sqlite3.connect(db_path)
        query = f"SELECT * FROM {table_name}"
        df = pd.read_sql_query(query, conn)
        new_texts = []
        for start_idx in range(0, len(df), chunk_size):
            chunk_rows = df.iloc[start_idx: start_idx + chunk_size]
            chunk_texts = [
                " | ".join([f"{col}: {row[col]}" for col in chunk_rows.columns])
                for _, row in chunk_rows.iterrows()
            ]
            new_texts.append("\n".join(chunk_texts))
        db_custom.add_texts(new_texts)
        db_custom.persist()
        conn.close()
        print(f"Ingested {len(df)} rows from {db_path} into custom_db")
    except Exception as e:
        print(f"Error ingesting {db_path}: {e}")


       

def store_message(user_id, role, content, chat_id=None):
    with SessionLocal() as session:
        session.add(
            Message(user_id=str(user_id), role=role, content=content, chat_id=chat_id)
        )
        session.commit()


def get_recent_messages(chat_id: str, limit: int = 6):
    with SessionLocal() as session:
        rows = session.execute(
            select(Message.role, Message.content)
            .where(Message.chat_id == chat_id)
            .order_by(Message.id.desc())
            .limit(limit)
        ).all()
    return list(reversed(rows))


def get_user_messages(user_id: str, limit: int = 50):
    with SessionLocal() as session:
        return session.execute(
            select(Message.role, Message.content, Message.timestamp)
            .where(Message.user_id == str(user_id))
            .order_by(Message.id.asc())
            .limit(limit)
        ).all()

# ================= LOCATION & WEATHER =================

WEATHERBIT_KEY = os.getenv("WEATHERBIT_KEY")

async def reverse_geocode(lat, lon):
    try:
        url = "https://api.opencagedata.com/geocode/v1/json"
        params = {"q": f"{lat},{lon}", "key": os.getenv("OPENCAGE_KEY")}
        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.get(url, params=params)
            data = res.json()
            if "results" in data and len(data["results"]) > 0:
                comp = data["results"][0]["components"]
                city = comp.get("city") or comp.get("town") or comp.get("village")
                state = comp.get("state")
                district = comp.get("state_district") or comp.get("county") or comp.get("suburb")
                return {"city": city, "district": district, "state": state}
    except Exception as e:
        print(f"Error in reverse geocode: {e}")
    return {"city": None, "district": None, "state": None}

async def get_soil_moisture(lat, lon):
    try:
        url = "https://api.weatherbit.io/v2.0/forecast/agweather"
        params = {"lat": lat, "lon": lon, "key": WEATHERBIT_KEY}
        async with httpx.AsyncClient(timeout=15.0) as client:
            res = await client.get(url, params=params)
            data = res.json()
            if "data" in data and len(data["data"]) > 0:
                latest = data["data"][0]
                moisture_0_10 = latest.get("soilm_0_10cm", "N/A")
                moisture_10_40 = latest.get("soilm_10_40cm", "N/A")
                moisture_40_100 = latest.get("soilm_40_100cm", "N/A")
                moisture_100_200 = latest.get("soilm_100_200cm", "N/A")
                temp = latest.get("temp_2m_avg", "N/A")
                precip = latest.get("precip", "N/A")
                return (
                    f"Latest Soil Moisture (mm): 0-10cm: {moisture_0_10}, "
                    f"10-40cm: {moisture_10_40}, 40-100cm: {moisture_40_100}, "
                    f"100-200cm: {moisture_100_200} | Temp: {temp}°C | Precip: {precip}mm"
                )
            return "Soil moisture data unavailable."
    except Exception as e:
        print(f"Error fetching soil moisture: {e}")
        return f"Error fetching soil moisture: {e}"



async def get_weather_forecast(lat: float, lon: float, days: int = 10):
    try:
        url = "https://api.weatherbit.io/v2.0/forecast/daily"
        params = {"lat": lat, "lon": lon, "days": days, "key": WEATHERBIT_KEY}
        async with httpx.AsyncClient(timeout=15.0) as client:
            res = await client.get(url, params=params)
            data = res.json()
            import json
            print("===== FULL DAILY WEATHER DATA =====")
            print(json.dumps(data, indent=2, ensure_ascii=False))
            print("===== END DATA =====")
            forecast_summary = []
            for day in data.get("data", []):
                date = day.get("datetime")
                temp = day.get("temp")
                precip = day.get("precip")
                rh = day.get("rh")
                wind = day.get("wind_spd")
                weather_desc = day.get("weather", {}).get("description", "")
                irrigation_needed = "Yes" if (precip is not None and precip < 5 and rh is not None and rh < 60) else "No"
                forecast_summary.append(
                    f"{date}: Temp={temp}°C, Precip={precip}mm, RH={rh}%, Wind={wind}m/s, "
                    f"Weather='{weather_desc}', Irrigation Needed={irrigation_needed}"
                )
            return "\n".join(forecast_summary) if forecast_summary else "Weather data unavailable."
    except Exception as e:
        print(f"Error fetching daily weather forecast: {e}")
        return f"Error fetching daily weather forecast: {e}"


def extract_city_from_query(query):
    match = re.search(r'\b(?:in|at)\s+([A-Za-z ]+)', query.lower())
    if match:
        return match.group(1).strip().title()
    return None


# ================= PROMPTS =================


IRRIGATION_PROMPTS = [
    {"instruction": "Suggest irrigation schedule for wheat in Punjab during Rabi season.", "output": "Irrigate wheat at crown root initiation (20–25 DAS), tillering (40–45 DAS), booting (65–70 DAS), flowering (90–95 DAS), and grain filling (110–115 DAS). In Punjab's cold winters, space irrigation wider to avoid waterlogging."},
    {"instruction": "How often should banana be irrigated in Kerala summer?", "output": "Bananas need irrigation every 3–4 days in summer, weekly in cooler months. Drip irrigation (10–15 liters/plant/day) is recommended."},
    # ...append more as you desire...
]

WEATHER_PROMPTS = [
    {"instruction": "Assess risk of frost on potato in Uttar Pradesh if temp drops to 2°C.", "output": "Potato foliage is frost-sensitive. At 2°C, leaf burn occurs. To protect: irrigate before night, cover with straw mulch, or use smoke fires to reduce frost."},
    # ...append more as you desire...
]

GOVT_PROMPTS = [
    {"instruction": "Where can a small farmer in Bihar get credit for drip irrigation?", "output": "Farmers can apply under PMKSY for 55–75% subsidy and use Kisan Credit Card for loan. Cooperative banks and NABARD also provide refinance support."},
    # ...append more as you desire...
]

MARKET_PROMPTS = [
    {"instruction": "Should a cotton farmer in Gujarat sell produce now at ₹6200 or wait?", "output": "Prices likely to rise ₹200–300 in 2 weeks. If farmer can store cotton safely, waiting is profitable. If urgent cash needed, partial sale now is safer."},
    # ...append more as you desire...
]

SEED_PROMPTS = [
    {"instruction": "Which rice variety is suitable for drought-prone Odisha with late monsoon?", "output": "Drought-tolerant short-duration varieties like Sahbhagi Dhan, CR Dhan 40, and DRR Dhan 42 are recommended. They mature early and tolerate water stress."},
    # ...append more as you desire...
]


def get_fewshot_examples(query):
    examples = []
    if any(word in query.lower() for word in ["irrigation", "irrigate", "water", "schedule", "crop moisture"]):
        examples += IRRIGATION_PROMPTS
    if any(word in query.lower() for word in ["frost", "cold", "temperature drop", "weather", "rain", "chill"]):
        examples += WEATHER_PROMPTS
    if any(word in query.lower() for word in ["loan", "credit", "subsidy", "insurance", "pmksy", "scheme", "government", "grant"]):
        examples += GOVT_PROMPTS
    if any(word in query.lower() for word in ["market", "price", "mandi", "sell", "storage", "profit", "timing"]):
        examples += MARKET_PROMPTS
    if any(word in query.lower() for word in ["seed", "variety", "resistance", "tolerant", "hybrid"]):
        examples += SEED_PROMPTS
    return examples[:3]

def safe_context(docs, max_chars=1500):
    if not docs:
        return ""
    text = " ".join([d.page_content for d in docs])
    return text[:max_chars]

# ================= MARKET PRICE TABLE =================

def get_market_price_table(commodity, district):
    try:
        # Get the most recent price date for the commodity and district
        query = text("""
            SELECT 
                "Market Name",
                "District Name",
                "Min Price(Rs./Quintal)",
                "Max Price(Rs./Quintal)",
                "Modal Price(Rs./Quintal)",
                "Price Date"
            FROM market_prices
            WHERE LOWER("Commodity") LIKE :commodity AND "District Name" LIKE :district
            AND "Price Date" = (
                SELECT MAX("Price Date") FROM market_prices
                WHERE LOWER("Commodity") LIKE :commodity AND "District Name" LIKE :district
            )
            ORDER BY "Market Name"
        """)
        params = {"commodity": f"%{commodity.lower()}%", "district": district}
        with engine.connect() as connection:
            df = pd.read_sql_query(query, connection, params=params)
        # 2. If not found, try to get prices for the nearby district (if provided)
        if df.empty and district:
            query_nearby = text("""
                SELECT 
                    "Market Name",
                    "District Name",
                    "Min Price(Rs./Quintal)",
                    "Max Price(Rs./Quintal)",
                    "Modal Price(Rs./Quintal)",
                    "Price Date"
                FROM market_prices
                WHERE LOWER("Commodity") LIKE :commodity AND "District Name" LIKE :district
                ORDER BY "Price Date" DESC
            """)
            with engine.connect() as connection:
                df = pd.read_sql_query(query_nearby, connection, params=params)
            if not df.empty:
                return (
                    f"No price data found for district '{district}'. Showing prices for nearby district '{district}':\n\n"
                    + df.to_markdown(index=False)
                )
        # 3. If still not found, show all available prices for the commodity
        if df.empty:
            query_all = text("""
                SELECT 
                    "Market Name",
                    "District Name",
                    "Min Price(Rs./Quintal)",
                    "Max Price(Rs./Quintal)",
                    "Modal Price(Rs./Quintal)",
                    "Price Date"
                FROM market_prices
                WHERE LOWER("Commodity") LIKE :commodity
                ORDER BY "Price Date" DESC
            """)
            with engine.connect() as connection:
                df = pd.read_sql_query(
                    query_all, connection, params={"commodity": f"%{commodity.lower()}%"}
                )
            if not df.empty:
                return (
                    f"No price data found for district '{district}'. Showing prices from all available regions:\n\n"
                    + df.to_markdown(index=False)
                )
            return "No price data found for this commodity."
        return df.to_markdown(index=False)
    except Exception as e:
        return f"Error: {e}"

# ================= MAIN ENDPOINT =================

@app.post("/ask")
async def ask(
    user_id: str = Form(...),
    chat_id: str = Form(...),
    query: str = Form(...),
    lat: float = Form(...),
    lon: float = Form(...),
    k: int = Form(3),
    lang: str = Form("en")

):
    store_message(user_id, "user", query, chat_id)

    # 1. Translate user query to English if needed
    if lang != "en":
        try:
            query_en = GoogleTranslator(source=lang, target="en").translate(query)
        except Exception as e:
            query_en = query  # fallback if translation fails
    else:
        query_en = query

    location_info = await reverse_geocode(lat, lon)
    state = location_info.get("state")
    district = location_info.get("district")
    city = location_info.get("city")

    # --- NEW: Fetch recent chat history for context ---
    history_rows = get_recent_messages(chat_id)

    chat_history_prompt = ""
    for role, content in history_rows:
        if role == "user":
            chat_history_prompt += f"Farmer: {content}\n"
        elif role == "assistant":
            chat_history_prompt += f"Assistant: {content}\n"

    # 🔹 Special case: cold tolerance
    if "temperature drop" in query.lower() or "cold" in query.lower():
        crop_match = re.search(r'\b(?:my|the)\s+([a-zA-Z ]+)\s+yield', query.lower())
        crop_name = crop_match.group(1).strip() if crop_match else None

        forecast = await get_weather_forecast(lat, lon, days=7)
        min_temps = []
        for line in forecast.split('\n'):
            match = re.search(r'Temp=([0-9.]+)', line)
            if match:
                min_temps.append(float(match.group(1)))
        next_week_min_temp = min(min_temps) if min_temps else None

   
    # Market price context
    market_context = ""
    commodity = ""
    if any(w in query_en.lower() for w in ["price", "market", "mandi", "sell"]):
        matches = re.findall(r"\b(?:of|for)\s+([a-zA-Z ]+)", query_en.lower())
        commodity = matches[-1].strip() if matches else ""
        market_context = get_market_price_table(commodity, district)

    # Few-shot examples
    examples = get_fewshot_examples(query_en)
    few_shot_prompt = ""
    if examples:
        for ex in examples:
            few_shot_prompt += f"Q: {ex['instruction']}\nA: {ex['output']}\n"

    # Knowledge context. Production reads durable pgvector chunks; local
    # development can continue to use the existing Chroma files until ingestion.
    if pgvector_ready():
        query_embedding = embedding_model.embed_query(query_en)
        main_context = "\n\n".join(
            search_chunks("general", query_embedding, limit=k)
        )
        seed_context = "\n\n".join(
            search_chunks("seeds", query_embedding, limit=k)
        )
        custom_context = "\n\n".join(
            search_chunks("custom", query_embedding, limit=k)
        )
        state_context = "\n\n".join(
            search_chunks("states", query_embedding, limit=k, state=state)
        ) if state else ""
    else:
        retriever_main = db.as_retriever(search_kwargs={"k": k})
        retriever_seeds = db_seeds.as_retriever(search_kwargs={"k": k})
        retriever_custom = db_custom.as_retriever(search_kwargs={"k": k})

        main_context = safe_context(retriever_main.get_relevant_documents(query_en))
        seed_context = safe_context(retriever_seeds.get_relevant_documents(query_en))
        custom_context = safe_context(retriever_custom.get_relevant_documents(query_en))
        state_context = ""
        if state:
            retriever_state = db_states.as_retriever(
                search_kwargs={"k": k, "filter": {"state": state}}
            )
            state_context = safe_context(retriever_state.get_relevant_documents(query_en))

    # Weather/soil snippet
    weather_context = ""
    if any(word in query.lower() for word in ["rain", "weather", "temperature", "forecast", "irrigate", "soil", "moisture"]):
        soil_moisture = await get_soil_moisture(lat, lon)
        weather_forecast = await get_weather_forecast(lat, lon)
        weather_context = f"Soil & Moisture: {soil_moisture}\nForecast: {weather_forecast[:1500]}"
    prompt_rules = (
        "Rules:\n"
        "Only provide market price information if the user explicitly asks for market price. In all other cases, do not include market price details.\n"
        "if the irrigation question is asked then DAS(days after sowing) should be explained not just DAS should be given it should be easy for the farmers\n"
        "For soil moisture data, don't just list numbers. Interpret what the readings mean (e.g., 'topsoil is dry', 'subsoil has adequate moisture') and give practical recommendations based on these levels.\n"
        "if you are giving weather forcast information then give in a structured manner not the raw details\n"
        "- Only answer the exact question asked. Do not provide extra explanations.\n"
        "- if the user asks for market prices then give details like market name min price max price and modal price in different rows not in a table format\n"
        "- For irrigation, weather, schemes, seeds, use best-practice examples above.\n"
        "- Keep your answer concise; stay under 100 words unless a table is required.\n"
        "- No repetition."
        " - Use the crop cold tolerance info to assess risk.\n"
        " - If the forecasted temperature is below the crop's threshold, warn the farmer.\n"
        " - If above, reassure the farmer.\n"
        " - Be concise and practical.\n"
        "For queries related to crop diseases or pesticides, do not return full raw database records. Instead, generate a concise, farmer-friendly summary that highlights only the most relevant disease, pest, or pesticide information from the data."
    )

    ai_prompt = f"""
    You are an agriculture assistant for Indian farmers.
    Farmer's Location → State: {state}, District: {district}, City: {city}

    Recent Conversation:
    {chat_history_prompt}

    Q&A examples:
    {few_shot_prompt}

    Market Prices (all markets in {district} for {commodity}):
    {market_context}

    Context (trimmed DBs):
    - General: {main_context}
    - Seed: {seed_context}
    - State: {state_context}
    - Custom: {custom_context}
    - Weather: {weather_context}

    Question: {query_en}
    
    {prompt_rules}
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": "You are a helpful agriculture assistant."},
            {"role": "user", "content": ai_prompt}
        ]
    )
    ai_content = response.choices[0].message.content

    # 2. Translate answer back to user's language if needed
    if lang != "en":
        try:
            ai_content = GoogleTranslator(source="en", target=lang).translate(ai_content)
        except Exception as e:
            pass  # fallback to English if translation fails

    store_message(user_id, "assistant", ai_content, chat_id)
    return {"query": query, "location": location_info, "response": ai_content}

@app.get("/history")
async def get_history(user_id: str, limit: int = 50):
    rows = get_user_messages(user_id, limit)
    history = [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in rows]
    return {"history": history}
