from websocket import WebSocketApp
import json
import time
import threading

MARKET_CHANNEL = "market"
USER_CHANNEL = "user"


class WebSocketOrderBook:
    def __init__(self, channel_type, url, data, auth, message_callback, verbose):
        self.channel_type = channel_type
        self.url = url
        self.data = data
        self.auth = auth
        self.message_callback = message_callback
        self.verbose = verbose
        furl = url + "/ws/" + channel_type
        self.ws = WebSocketApp(
            furl,
            on_message=self.on_message,
            on_error=self.on_error,
            on_close=self.on_close,
            on_open=self.on_open,
        )
        self.orderbooks = {}

    def on_message(self, ws, message):
        print(f"message: {message}")
        pass

    def on_error(self, ws, error):
        print("Error: ", error)
        exit(1)

    def on_close(self, ws, close_status_code, close_msg):
        print("closing")
        exit(0)

    def on_open(self, ws):
        if self.channel_type == MARKET_CHANNEL:
            ws.send(json.dumps({"assets_ids": self.data, "type": MARKET_CHANNEL}))
        elif self.channel_type == USER_CHANNEL and self.auth:
            ws.send(
                json.dumps(
                    {"markets": self.data, "type": USER_CHANNEL, "auth": self.auth}
                )
            )
        else:
            exit(1)

        thr = threading.Thread(target=self.ping, args=(ws,))
        thr.start()

    def ping(self, ws):
        while True:
            ws.send("PING")
            time.sleep(10)

    def run(self):
        self.ws.run_forever()


if __name__ == "__main__":
    url = "wss://ws-subscriptions-clob.polymarket.com"
    # Complete these by exporting them from your initialized client.
    api_key = "2990785f-0051-0340-a93c-a749cb957e7b"
    api_secret = "3C4ZqP1ezoYD2npdjGOCrlcUQpP1lpZf897kG4ATTqc="
    api_passphrase = "01a4a6feee206ac17ae6f9113e5b403422d98031f1dbbb09dfe22831fca8beb8"

    asset_ids = [
        "85802658614434705892427744966084846743933228591181750205305618972690554243484",
        "40173709975855987151449583871559555655935593067398921114616931659628596363399",
    ]

    # condition_ids = [
    #     "0x49949e2d92fb188563dc8ca296b13f865d57987e0ed285a93c9b885052672e0b"
    # ]

    # auth = {"apiKey": api_key, "secret": api_secret, "passphrase": api_passphrase}
    auth = None

    market_connection = WebSocketOrderBook(
        MARKET_CHANNEL, url, asset_ids, auth, None, True
    )

    market_connection.run()
