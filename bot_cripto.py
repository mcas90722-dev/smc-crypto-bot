from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
import json
import os
from zoneinfo import ZoneInfo

from ctrader_open_api import Client, EndPoints, Protobuf, TcpProtocol
from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import ProtoHeartbeatEvent
from ctrader_open_api.messages.OpenApiMessages_pb2 import (
    ProtoOAAccountAuthReq,
    ProtoOAAccountAuthRes,
    ProtoOAApplicationAuthReq,
    ProtoOAApplicationAuthRes,
    ProtoOAErrorRes,
    ProtoOAGetTrendbarsReq,
    ProtoOAGetTrendbarsRes,
    ProtoOANewOrderReq,
    ProtoOASymbolsListReq,
    ProtoOASymbolsListRes,
)
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import (
    ProtoOAOrderType,
    ProtoOATradeSide,
    ProtoOATrendbarPeriod,
)
from google import genai
from google.genai import types
import pandas as pd
import requests
from twisted.internet import reactor

# ==============================================================================
# 1. CONFIGURACIÓN GENERAL (HORA CST - MÉXICO)
# ==============================================================================
CST = ZoneInfo("America/Mexico_City")

# Franja reservada para el Bot 1 (Divisas y Oro en la mañana)
BLOQUEO_MANANA_INICIO = time(7, 0)
BLOQUEO_MANANA_FIN = time(10, 30)

# Parámetros ajustables de estructura / confirmación
LOOKBACK_1H = 12
MECHA_MIN_RATIO = 0.22

# Ajusta volume_units según el mínimo de tu cuenta demo en Pepperstone
CRIPTO_CONFIG = {
    "BTCUSD": {"riesgo_pct": 0.5, "rr_minimo": 2.0, "digits": 2, "volume_units": 100},
    "ETHUSD": {"riesgo_pct": 0.5, "rr_minimo": 2.0, "digits": 2, "volume_units": 100},
    "SOLUSD": {"riesgo_pct": 0.5, "rr_minimo": 2.0, "digits": 3, "volume_units": 100},
    "BNBUSD": {"riesgo_pct": 0.5, "rr_minimo": 2.0, "digits": 2, "volume_units": 100},
}

CONFIDENCE_MINIMA = 75
MODELO_IA = "gemini-2.5-flash"
EJECUTAR_ORDENES_DEMO = True  # Pon False si solo quieres alertas sin operar en demo

# Secretos desde GitHub Actions
CTRADER_APP_ID = os.environ.get("CTRADER_APP_ID", "").strip()
CTRADER_CLIENT_ID = os.environ.get("CTRADER_CLIENT_ID", "").strip()
CTRADER_CLIENT_SECRET = os.environ.get("CTRADER_CLIENT_SECRET", "").strip()
CTRADER_ACCESS_TOKEN = os.environ.get("CTRADER_ACCESS_TOKEN", "").strip()
CTRADER_ACCOUNT_ID = os.environ.get("CTRADER_ACCOUNT_ID", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()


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
# 2. CTRADER OPEN API: VELAS 1H Y 15M + EJECUCIÓN DEMO
# ==============================================================================
def trendbars_a_dataframe(trendbars: list, digits: int = 2) -> pd.DataFrame:
  filas = []
  for bar in trendbars:
    low_raw = getattr(bar, "low", None)
    if low_raw is None:
      continue

    delta_open = getattr(bar, "deltaOpen", 0) or 0
    delta_high = getattr(bar, "deltaHigh", 0) or 0
    delta_close = getattr(bar, "deltaClose", 0) or 0
    ts_min = getattr(bar, "utcTimestampInMinutes", None)

    low_val = round(float(low_raw) / 100000.0, digits)
    open_val = round((float(low_raw) + float(delta_open)) / 100000.0, digits)
    high_val = round((float(low_raw) + float(delta_high)) / 100000.0, digits)
    close_val = round((float(low_raw) + float(delta_close)) / 100000.0, digits)

    filas.append({
        "timestamp_min": ts_min,
        "open": open_val,
        "high": high_val,
        "low": low_val,
        "close": close_val,
    })

  if not filas:
    return pd.DataFrame(columns=["open", "high", "low", "close"])

  df = pd.DataFrame(filas)
  if "timestamp_min" in df.columns and df["timestamp_min"].notna().any():
    df = df.sort_values("timestamp_min").reset_index(drop=True)
  return df[["open", "high", "low", "close"]]


def enviar_orden_ctrader(
    client,
    account_id: int,
    symbol_id: int,
    symbol: str,
    action: str,
    volume_units: int,
    sl: float,
    tp: float,
) -> str:
  if not EJECUTAR_ORDENES_DEMO:
    return f"Modo preparación (orden {action} en {symbol} no enviada a demo {account_id})"

  lado = ProtoOATradeSide.BUY if action == "BUY" else ProtoOATradeSide.SELL
  req = ProtoOANewOrderReq()
  req.ctidTraderAccountId = account_id
  req.symbolId = symbol_id
  req.orderType = ProtoOAOrderType.MARKET
  req.tradeSide = lado
  req.volume = int(volume_units)
  req.stopLoss = float(sl)
  req.takeProfit = float(tp)
  client.send(req)
  return (
      f"Orden {action} en {symbol} enviada a demo {account_id} "
      f"(vol={volume_units}, SL={sl}, TP={tp})"
  )


def ejecutar_flujo_cripto_ctrader(
    simbolos_digits: dict[str, int],
    timeout_seg: int = 40,
) -> tuple[dict[str, tuple[pd.DataFrame, pd.DataFrame]], dict[str, int], object | None, int]:
  client_id_efectivo = CTRADER_CLIENT_ID or CTRADER_APP_ID
  if (
      not client_id_efectivo
      or not CTRADER_CLIENT_SECRET
      or not CTRADER_ACCESS_TOKEN
      or not CTRADER_ACCOUNT_ID
  ):
    raise RuntimeError("Faltan credenciales o secretos de cTrader Open API.")

  account_id = int(CTRADER_ACCOUNT_ID)
  client = Client(
      EndPoints.PROTOBUF_DEMO_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol
  )
  resultados: dict[str, dict[str, pd.DataFrame]] = {s: {} for s in simbolos_digits}
  symbol_ids: dict[str, int] = {}
  pendientes: list[tuple[str, str, int]] = []
  actual_ctx: dict[str, object] = {}
  finalizado = False

  def cerrar_y_salir() -> None:
    nonlocal finalizado
    if not finalizado:
      finalizado = True
      if reactor.running:
        reactor.callFromThread(reactor.stop)

  def pedir_tanda() -> None:
    if not pendientes:
      cerrar_y_salir()
      return
    nombre, tf_label, sym_id = pendientes.pop(0)
    actual_ctx["symbol"] = nombre
    actual_ctx["tf"] = tf_label

    ahora_utc = datetime.now(timezone.utc)
    if tf_label == "1h":
      periodo = ProtoOATrendbarPeriod.H1
      desde_utc = ahora_utc - timedelta(days=14)
    else:
      periodo = ProtoOATrendbarPeriod.M15
      desde_utc = ahora_utc - timedelta(days=4)

    req = ProtoOAGetTrendbarsReq()
    req.ctidTraderAccountId = account_id
    req.symbolId = sym_id
    req.period = periodo
    req.fromTimestamp = int(desde_utc.timestamp() * 1000)
    req.toTimestamp = int(ahora_utc.timestamp() * 1000)
    client.send(req)

  def on_message(_client, msg) -> None:
    if msg.payloadType == ProtoHeartbeatEvent().payloadType:
      return

    if msg.payloadType == ProtoOAErrorRes().payloadType:
      err = Protobuf.extract(msg)
      print(
          "Error cTrader:",
          getattr(err, "errorCode", ""),
          getattr(err, "description", ""),
      )
      cerrar_y_salir()

    elif msg.payloadType == ProtoOAApplicationAuthRes().payloadType:
      print("App cTrader autenticada.")
      auth_acc = ProtoOAAccountAuthReq()
      auth_acc.ctidTraderAccountId = account_id
      auth_acc.accessToken = CTRADER_ACCESS_TOKEN
      client.send(auth_acc)

    elif msg.payloadType == ProtoOAAccountAuthRes().payloadType:
      print("Cuenta cTrader autenticada correctamente.")
      sym_req = ProtoOASymbolsListReq()
      sym_req.ctidTraderAccountId = account_id
      sym_req.includeArchivedSymbols = False
      client.send(sym_req)

    elif msg.payloadType == ProtoOASymbolsListRes().payloadType:
      res = Protobuf.extract(msg)
      encontrados = []
      for sym in res.symbol:
        nombre = getattr(sym, "symbolName", "")
        if nombre in simbolos_digits:
          sym_id = int(sym.symbolId)
          symbol_ids[nombre] = sym_id
          encontrados.append(f"{nombre}(id={sym_id})")
          pendientes.append((nombre, "1h", sym_id))
          pendientes.append((nombre, "15m", sym_id))
      print("Símbolos cripto detectados en cuenta demo:", encontrados)
      pedir_tanda()

    elif msg.payloadType == ProtoOAGetTrendbarsRes().payloadType:
      res = Protobuf.extract(msg)
      nombre = str(actual_ctx.get("symbol", ""))
      tf_label = str(actual_ctx.get("tf", ""))
      if nombre and tf_label:
        digits = simbolos_digits[nombre]
        df_bars = trendbars_a_dataframe(list(res.trendbar), digits=digits)
        print(f"Velas recibidas {nombre} [{tf_label}]: {len(df_bars)} filas")
        resultados[nombre][tf_label] = df_bars
      pedir_tanda()

  def on_connected(_client) -> None:
    auth_app = ProtoOAApplicationAuthReq()
    auth_app.clientId = client_id_efectivo
    auth_app.clientSecret = CTRADER_CLIENT_SECRET
    client.send(auth_app)

  client.setConnectedCallback(on_connected)
  client.setMessageReceivedCallback(on_message)
  client.startService()

  timer = reactor.callLater(timeout_seg, cerrar_y_salir)
  reactor.run(installSignalHandlers=False)
  if timer.active():
    timer.cancel()

  salida: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
  for s, data in resultados.items():
    if "1h" in data and "15m" in data:
      salida[s] = (data["1h"], data["15m"])
  return salida, symbol_ids, client, account_id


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
    velas_posteriores: pd.DataFrame, sesgo: str, extremo: float | None
) -> bool:
  if extremo is None or velas_posteriores is None or velas_posteriores.empty:
    return False
  if sesgo == "ALCISTA":
    return bool((velas_posteriores["low"] <= extremo).any())
  if sesgo == "BAJISTA":
    return bool((velas_posteriores["high"] >= extremo).any())
  return True


def analizar_cripto_1h_15m(
    symbol: str, df_1h: pd.DataFrame, df_15m: pd.DataFrame
) -> SetupCripto | None:
  if len(df_1h) < LOOKBACK_1H + 3 or len(df_15m) < 60:
    print(f"[DIAG-CRIPTO] {symbol}: velas insuficientes (1h={len(df_1h)}, 15m={len(df_15m)}).")
    return None

  df_15m = df_15m.copy()
  df_15m["ema50"] = calcular_ema(df_15m["close"], 50)

  ultimo_cierre_1h = float(df_1h["close"].iloc[-1])
  ventana_1h = df_1h.iloc[-(LOOKBACK_1H + 1):-1]
  max_prev_1h = float(ventana_1h["high"].max())
  min_prev_1h = float(ventana_1h["low"].min())

  sesgo_1h = "NEUTRO"
  borde: float | None = None
  extremo: float | None = None
  pos_base: int | None = None

  if ultimo_cierre_1h > max_prev_1h:
    sesgo_1h = "ALCISTA"
    velas_previas = df_1h.iloc[:-1]
    velas_opuestas = velas_previas[velas_previas["close"] < velas_previas["open"]]
    if velas_opuestas.empty:
      print(f"[DIAG-CRIPTO] {symbol}: sesgo=ALCISTA sin vela base bajista.")
      return None
    idx_base = velas_opuestas.index[-1]
    pos_base = int(df_1h.index.get_loc(idx_base))
    vela_base = df_1h.iloc[pos_base]
    borde = float(vela_base["high"])
    extremo = float(vela_base["low"])
  elif ultimo_cierre_1h < min_prev_1h:
    sesgo_1h = "BAJISTA"
    velas_previas = df_1h.iloc[:-1]
    velas_opuestas = velas_previas[velas_previas["close"] > velas_previas["open"]]
    if velas_opuestas.empty:
      print(f"[DIAG-CRIPTO] {symbol}: sesgo=BAJISTA sin vela base alcista.")
      return None
    idx_base = velas_opuestas.index[-1]
    pos_base = int(df_1h.index.get_loc(idx_base))
    vela_base = df_1h.iloc[pos_base]
    borde = float(vela_base["low"])
    extremo = float(vela_base["high"])

  zona_limpia = False
  if sesgo_1h in ("ALCISTA", "BAJISTA") and pos_base is not None:
    velas_posteriores = df_1h.iloc[pos_base + 1:]
    zona_limpia = not zona_esta_mitigada(velas_posteriores, sesgo_1h, extremo)

  ultima_15m = df_15m.iloc[-1]
  precio_15m = float(ultima_15m["close"])
  ema50_15m = float(ultima_15m["ema50"])
  rango_vela = max(float(ultima_15m["high"]) - float(ultima_15m["low"]), 1e-9)

  mecha_inferior = min(
      float(ultima_15m["open"]), float(ultima_15m["close"])
  ) - float(ultima_15m["low"])
  mecha_superior = float(ultima_15m["high"]) - max(
      float(ultima_15m["open"]), float(ultima_15m["close"])
  )
  ratio_inf = mecha_inferior / rango_vela
  ratio_sup = mecha_superior / rango_vela

  if (
      sesgo_1h == "ALCISTA"
      and precio_15m >= ema50_15m
      and ratio_inf >= MECHA_MIN_RATIO
  ):
    reaccion_15m = "RECHAZO_ALCISTA"
  elif (
      sesgo_1h == "BAJISTA"
      and precio_15m <= ema50_15m
      and ratio_sup >= MECHA_MIN_RATIO
  ):
    reaccion_15m = "RECHAZO_BAJISTA"
  else:
    reaccion_15m = "SIN_CONFIRMACION"

  digits = CRIPTO_CONFIG[symbol]["digits"]
  print(
      f"[DIAG-CRIPTO] {symbol}: sesgo={sesgo_1h} zona_limpia={zona_limpia} "
      f"reaccion={reaccion_15m} p15={precio_15m:.{digits}f} ema50={ema50_15m:.{digits}f} "
      f"mech_inf={ratio_inf:.2f} mech_sup={ratio_sup:.2f}"
  )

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
# 4. CEREBRO IA (JSON), EJECUCIÓN DEMO Y TELEGRAM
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
    if not isinstance(data, dict) or data.get("action") not in (
        "BUY",
        "SELL",
        "WAIT",
    ):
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


def validar_y_actuar_cripto(
    setup: SetupCripto,
    decision: dict,
    symbol_id: int | None,
    client,
    account_id: int,
) -> str:
  cfg = CRIPTO_CONFIG[setup.symbol]
  action = decision.get("action", "WAIT")
  confidence = int(decision.get("confidence", 0) or 0)
  sl = decision.get("stop_loss")
  tp = decision.get("take_profit")
  reason = decision.get("reason", "Sin detalle")

  if not setup.zona_limpia_1h or setup.reaccion_15m == "SIN_CONFIRMACION":
    return f"[BOT-CRIPTO] {setup.symbol} [WAIT]: Sin zona limpia 1h o sin confirmación 15m/EMA50."

  if (
      action not in ("BUY", "SELL")
      or confidence < CONFIDENCE_MINIMA
      or sl is None
      or tp is None
  ):
    return f"[BOT-CRIPTO] {setup.symbol} [WAIT] ({confidence}%): {reason}"

  if symbol_id is None:
    estado_orden = f"Sin symbolId para {setup.symbol}; orden no enviada"
  else:
    estado_orden = enviar_orden_ctrader(
        client=client,
        account_id=account_id,
        symbol_id=symbol_id,
        symbol=setup.symbol,
        action=action,
        volume_units=cfg["volume_units"],
        sl=float(sl),
        tp=float(tp),
    )

  return (
      f"[BOT-CRIPTO] SEÑAL {action} en {setup.symbol} (Confianza: {confidence}%)\n"
      f"1h: {setup.sesgo_1h} (Zona limpia) | 15m: {setup.reaccion_15m} | EMA50: {setup.ema50_15m}\n"
      f"Precio: {setup.precio_15m} | SL: {sl} | TP: {tp} | Riesgo: {cfg['riesgo_pct']}%\n"
      f"Estado: {estado_orden}\n"
      f"Motivo: {reason}"
  )


def notificar_telegram(mensaje: str) -> None:
  if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
    print("[TELEGRAM] Faltan TELEGRAM_TOKEN o TELEGRAM_CHAT_ID.")
    return
  try:
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    resp = requests.post(
        url, json={"chat_id": TELEGRAM_CHAT_ID, "text": mensaje}, timeout=15
    )
    print(f"[TELEGRAM] status={resp.status_code}")
  except Exception as exc:
    print(f"[TELEGRAM] Error al enviar: {exc}")


def main() -> None:
  ahora_cst = datetime.now(CST)
  print(f"Ejecución Bot Cripto ({ahora_cst.strftime('%Y-%m-%d %H:%M CST')})")

  if not esta_habilitado_horario_cripto(ahora_cst):
    print("Pausado temporalmente por franja matutina del Bot 1 en CST.")
    return

  simbolos_digits = {s: cfg["digits"] for s, cfg in CRIPTO_CONFIG.items()}
  velas_por_simbolo, symbol_ids, client, account_id = ejecutar_flujo_cripto_ctrader(
      simbolos_digits
  )

  for symbol, cfg in CRIPTO_CONFIG.items():
    if symbol not in velas_por_simbolo:
      print(f"- {symbol}: no encontrado o sin velas en la cuenta demo.")
      continue

    df_1h, df_15m = velas_por_simbolo[symbol]
    setup = analizar_cripto_1h_15m(symbol, df_1h, df_15m)
    if setup is None:
      print(f"- {symbol}: velas insuficientes para evaluar 1h/15m.")
      continue

    decision = consultar_ia_cripto(setup, cfg["rr_minimo"])
    resultado = validar_y_actuar_cripto(
        setup, decision, symbol_ids.get(symbol), client, account_id
    )
    print(resultado)
    if "SEÑAL " in resultado:
      notificar_telegram(resultado)


if __name__ == "__main__":
  main()
