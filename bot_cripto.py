from dataclasses import dataclass
from datetime import datetime, time
import json
import os
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types
import pandas as pd
import requests

# ==============================================================================
# 1. CONFIGURACIÓN GENERAL (HORA CST - MÉXICO)
# ==============================================================================
CST = ZoneInfo("America/Mexico_City")

# Franja reservada para el Bot 1 (Divisas y Oro en la mañana)
BLOQUEO_MANANA_INICIO = time(7, 0)
BLOQUEO_MANANA_FIN = time(10, 30)

# Activos cripto configurados en la cuenta demo
CRIPTO_CONFIG = {
    "BTCUSD": {"riesgo_pct": 0.5, "rr_minimo": 2.0, "digits": 2},
    "ETHUSD": {"riesgo_pct": 0.5, "rr_minimo": 2.0, "digits": 2},
    "SOLUSD": {"riesgo_pct": 0.5, "rr_minimo": 2.0, "digits": 3},
    "BNBUSD": {"riesgo_pct": 0.5, "rr_minimo": 2.0, "digits": 2},
}

CONFIDENCE_MINIMA = 75
MODELO_IA = "gemini-2.5-flash"

# Secretos desde GitHub Actions
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
CTRADER_CLIENT_ID = os.environ.get("CTRADER_CLIENT_ID", "")
CTRADER_CLIENT_SECRET = os.environ.get("CTRADER_CLIENT_SECRET", "")
CTRADER_ACCESS_TOKEN = os.environ.get("CTRADER_ACCESS_TOKEN", "")
CTRADER_ACCOUNT_ID = os.environ.get("CTRADER_ACCOUNT_ID", "")


@dataclass
class SetupCripto:
  symbol: str
  sesgo_1h: str
  zona_limpia_1h: bool
  zona_borde: float | None
  zona_extremo: float | None
  precio_15m: float
  ema50_15m: float
  reaccion_15m: str


# ==============================================================================
# 2. CONVERSIÓN DE VELAS CTRADER OPEN API (1H Y 15M -> OPEN, HIGH, LOW, CLOSE)
# ==============================================================================
def trendbars_a_dataframe(trendbars: list, digits: int = 2) -> pd.DataFrame:
  """
    Convierte una lista de ProtoOATrendbar de cTrader Open API a un DataFrame
    con columnas open, high, low y close en precios reales.
    """
  filas = []
  for bar in trendbars:
    low_raw = getattr(bar, "low", None) if not isinstance(bar, dict) else bar.get("low")
    if low_raw is None:
      continue

    delta_open = getattr(bar, "deltaOpen", 0) if not isinstance(bar, dict) else bar.get("deltaOpen", 0)
    delta_high = getattr(bar, "deltaHigh", 0) if not isinstance(bar, dict) else bar.get("deltaHigh", 0)
    delta_close = getattr(bar, "deltaClose", 0) if not isinstance(bar, dict) else bar.get("deltaClose", 0)
    ts_min = (
        getattr(bar, "utcTimestampInMinutes", None)
        if not isinstance(bar, dict)
        else bar.get("utcTimestampInMinutes")
    )

    low_val = round(float(low_raw) / 100000.0, digits)
    open_val = round((float(low_raw) + float(delta_open or 0)) / 100000.0, digits)
    high_val = round((float(low_raw) + float(delta_high or 0)) / 100000.0, digits)
    close_val = round((float(low_raw) + float(delta_close or 0)) / 100000.0, digits)

    filas.append({
        "timestamp_min": ts_min,
        "open": open_val,
        "high": high_val,
        "low": low_val,
        "close": close_val,
    })

  if not filas:
    return pd.DataFrame(columns=["timestamp_min", "open", "high", "low", "close"])

  df = pd.DataFrame(filas)
  if "timestamp_min" in df.columns and df["timestamp_min"].notna().any():
    df = df.sort_values("timestamp_min").reset_index(drop=True)
  return df[["open", "high", "low", "close"]]


def obtener_velas_cripto(symbol: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
  """
    Obtiene velas de 1h y 15m mediante ProtoOAGetTrendbarsReq (cTrader Open API).
    Conecta aquí el envío de ProtoOAGetTrendbarsReq con tu ctidTraderAccountId,
    symbolId, fromTimestamp, toTimestamp y period (H1 y M15) usando trendbars_a_dataframe.
    """
  if not CTRADER_ACCESS_TOKEN or not CTRADER_ACCOUNT_ID:
    return None
  return None


# ==============================================================================
# 3. FILTRO HORARIO Y ANÁLISIS TÉCNICO (1H -> 15M + EMA 50)
# ==============================================================================
def esta_habilitado_horario_cripto(ahora_cst: datetime) -> bool:
  hora_actual = ahora_cst.time()
  if BLOQUEO_MANANA_INICIO <= hora_actual <= BLOQUEO_MANANA_FIN:
    return False
  return True


def calcular_ema(serie: pd.Series, periodo: int = 50) -> pd.Series:
  return serie.ewm(span=periodo, adjust=False).mean()


def zona_esta_mitigada(
    velas_posteriores: pd.DataFrame,
    sesgo: str,
    extremo: float,
) -> bool:
  if velas_posteriores.empty:
    return False
  if sesgo == "ALCISTA":
    return bool((velas_posteriores["low"] <= extremo).any())
  if sesgo == "BAJISTA":
    return bool((velas_posteriores["high"] >= extremo).any())
  return True


def analizar_cripto_1h_15m(
    symbol: str,
    df_1h: pd.DataFrame,
    df_15m: pd.DataFrame,
) -> SetupCripto | None:
  columnas_requeridas = {"open", "high", "low", "close"}
  if not columnas_requeridas.issubset(df_1h.columns) or not columnas_requeridas.issubset(df_15m.columns):
    return None
  if len(df_1h) < 10 or len(df_15m) < 60:
    return None

  df_15m = df_15m.copy()
  df_15m["ema50"] = calcular_ema(df_15m["close"], 50)

  ultimo_cierre_1h = float(df_1h["close"].iloc[-1])
  max_prev_1h = float(df_1h["high"].iloc[-6:-1].max())
  min_prev_1h = float(df_1h["low"].iloc[-6:-1].min())

  if ultimo_cierre_1h > max_prev_1h:
    sesgo_1h = "ALCISTA"
    velas_opuestas = df_1h[df_1h["close"] < df_1h["open"]]
    if velas_opuestas.empty:
      return None
    vela_base = velas_opuestas.iloc[-1]
    borde = float(vela_base["high"])
    extremo = float(vela_base["low"])
  elif ultimo_cierre_1h < min_prev_1h:
    sesgo_1h = "BAJISTA"
    velas_opuestas = df_1h[df_1h["close"] > df_1h["open"]]
    if velas_opuestas.empty:
      return None
    vela_base = velas_opuestas.iloc[-1]
    borde = float(vela_base["low"])
    extremo = float(vela_base["high"])
  else:
    sesgo_1h = "NEUTRO"
    borde = None
    extremo = None

  zona_limpia = False
  if sesgo_1h in ("ALCISTA", "BAJISTA") and borde is not None and extremo is not None:
    zona_limpia = not zona_esta_mitigada(df_1h.iloc[-2:], sesgo_1h, extremo)

  ultima_15m = df_15m.iloc[-1]
  precio_15m = float(ultima_15m["close"])
  ema50_15m = float(ultima_15m["ema50"])
  rango_vela = max(float(ultima_15m["high"]) - float(ultima_15m["low"]), 1e-9)

  mecha_inferior = min(float(ultima_15m["open"]), float(ultima_15m["close"])) - float(ultima_15m["low"])
  mecha_superior = float(ultima_15m["high"]) - max(float(ultima_15m["open"]), float(ultima_15m["close"]))

  if sesgo_1h == "ALCISTA" and precio_15m >= ema50_15m and (mecha_inferior / rango_vela) >= 0.35:
    reaccion_15m = "RECHAZO_ALCISTA"
  elif sesgo_1h == "BAJISTA" and precio_15m <= ema50_15m and (mecha_superior / rango_vela) >= 0.35:
    reaccion_15m = "RECHAZO_BAJISTA"
  else:
    reaccion_15m = "SIN_CONFIRMACION"

  digits = CRIPTO_CONFIG[symbol]["digits"]
  return SetupCripto(
      symbol=symbol,
      sesgo_1h=sesgo_1h,
      zona_limpia_1h=zona_limpia,
      zona_borde=round(borde, digits) if borde is not None else None,
      zona_extremo=round(extremo, digits) if extremo is not None else None,
      precio_15m=round(precio_15m, digits),
      ema50_15m=round(ema50_15m, digits),
      reaccion_15m=reaccion_15m,
  )


# ==============================================================================
# 4. CEREBRO IA (JSON) Y CANDADOS DE RIESGO
# ==============================================================================
def consultar_ia_cripto(setup: SetupCripto, rr_minimo: float) -> dict:
  if not GEMINI_API_KEY:
    return {
        "action": "WAIT",
        "confidence": 0,
        "stop_loss": None,
        "take_profit": None,
        "reason": "Falta GEMINI_API_KEY",
    }

  client = genai.Client(api_key=GEMINI_API_KEY)
  payload = {
      "symbol": setup.symbol,
      "sesgo_1h": setup.sesgo_1h,
      "zona_limpia_1h": setup.zona_limpia_1h,
      "zona_borde": setup.zona_borde,
      "zona_extremo": setup.zona_extremo,
      "precio_15m": setup.precio_15m,
      "ema50_15m": setup.ema50_15m,
      "reaccion_15m": setup.reaccion_15m,
      "rr_minimo": rr_minimo,
  }

  prompt = f"""
    Evalúa este setup cripto en temporalidades 1h y 15m:
    1. Solo opera a favor del sesgo de 1h si zona_limpia_1h es true.
    2. Exige confirmación en 15m con la EMA 50.
    3. Ante duda o falta de confluencia, responde SIEMPRE "WAIT".
    4. Si es BUY o SELL, incluye stop_loss y take_profit con mínimo {rr_minimo}R.

    Datos:
    {json.dumps(payload)}

    Responde ÚNICAMENTE con un JSON válido:
    - "action": "BUY" | "SELL" | "WAIT"
    - "confidence": entero 0-100
    - "stop_loss": número o null
    - "take_profit": número o null
    - "reason": resumen corto en español
    """

  try:
    resp = client.models.generate_content(
        model=MODELO_IA,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    data = json.loads(resp.text)
    if not isinstance(data, dict) or data.get("action") not in ("BUY", "SELL", "WAIT"):
      raise ValueError("JSON inválido")
    return data
  except Exception as exc:
    return {
        "action": "WAIT",
        "confidence": 0,
        "stop_loss": None,
        "take_profit": None,
        "reason": f"Error en JSON de IA: {exc}",
    }


def validar_y_actuar_cripto(setup: SetupCripto, decision: dict) -> str:
  cfg = CRIPTO_CONFIG[setup.symbol]
  action = decision.get("action", "WAIT")
  confidence = int(decision.get("confidence", 0) or 0)
  sl = decision.get("stop_loss")
  tp = decision.get("take_profit")
  reason = decision.get("reason", "Sin detalle")

  if not setup.zona_limpia_1h or setup.reaccion_15m == "SIN_CONFIRMACION":
    return f"[BOT-CRIPTO] {setup.symbol} [WAIT]: Sin zona limpia 1h o sin confirmación 15m/EMA50."

  if action not in ("BUY", "SELL") or confidence < CONFIDENCE_MINIMA or sl is None or tp is None:
    return f"[BOT-CRIPTO] {setup.symbol} [WAIT] ({confidence}%): {reason}"

  # Aquí irá la orden en la cuenta demo (CTRADER_ACCOUNT_ID = 49885396) cuando conectes la ejecución
  return (
      f"[BOT-CRIPTO] SEÑAL {action} en {setup.symbol} (Confianza: {confidence}%)\n"
      f"1h: {setup.sesgo_1h} (Zona limpia) | 15m: {setup.reaccion_15m} | EMA50: {setup.ema50_15m}\n"
      f"Precio: {setup.precio_15m} | SL: {sl} | TP: {tp} | Riesgo: {cfg['riesgo_pct']}%\n"
      f"Motivo: {reason}"
  )


def notificar_telegram(mensaje: str) -> None:
  if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
    return
  url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
  requests.post(
      url,
      json={"chat_id": TELEGRAM_CHAT_ID, "text": mensaje},
      timeout=15,
  )


def main() -> None:
  ahora_cst = datetime.now(CST)
  print(f"Ejecución Bot Cripto ({ahora_cst.strftime('%Y-%m-%d %H:%M CST')})")

  if not esta_habilitado_horario_cripto(ahora_cst):
    print("Pausado temporalmente por franja matutina del Bot 1 en CST.")
    return

  for symbol, cfg in CRIPTO_CONFIG.items():
    velas = obtener_velas_cripto(symbol)
    if velas is None:
      print(f"- {symbol}: dentro de horario, pendiente conectar velas reales.")
      continue

    df_1h, df_15m = velas
    setup = analizar_cripto_1h_15m(symbol, df_1h, df_15m)
    if setup is None:
      print(f"- {symbol}: velas insuficientes o sin columnas OHLC.")
      continue

    decision = consultar_ia_cripto(setup, cfg["rr_minimo"])
    resultado = validar_y_actuar_cripto(setup, decision)
    print(resultado)
    if "SEÑAL " in resultado:
      notificar_telegram(resultado)


if __name__ == "__main__":
  main()
