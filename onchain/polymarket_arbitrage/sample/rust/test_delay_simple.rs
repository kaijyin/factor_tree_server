use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::env;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio_tungstenite::{connect_async, tungstenite::Message};
use futures_util::{SinkExt, StreamExt};
use reqwest::Client;

#[derive(Debug, Serialize, Deserialize)]
struct OrderResponse {
    success: bool,
    order_id: Option<String>,
    error_msg: Option<String>,
    taking_amount: Option<String>,
    making_amount: Option<String>,
    status: Option<String>,
    transactions_hashes: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct TradeMessage {
    asset_id: String,
    event_type: String,
    price: Option<String>,
    size: Option<String>,
    side: Option<String>,
    timestamp: Option<String>,
    market: Option<String>,
    fee_rate_bps: Option<String>,
}

#[derive(Debug, Serialize)]
struct MarketOrderRequest {
    token_id: String,
    amount: f64,
    side: String,
}

struct DelayTester {
    token_id: String,
    private_key: String,
    proxy_address: String,
    order_sent_time: Arc<Mutex<Option<Instant>>>,
    order_received_time: Arc<Mutex<Option<Instant>>>,
    test_completed: Arc<Mutex<bool>>,
    order_id: Arc<Mutex<Option<String>>>,
}

impl DelayTester {
    fn new(token_id: String, private_key: String, proxy_address: String) -> Self {
        Self {
            token_id,
            private_key,
            proxy_address,
            order_sent_time: Arc::new(Mutex::new(None)),
            order_received_time: Arc::new(Mutex::new(None)),
            test_completed: Arc::new(Mutex::new(false)),
            order_id: Arc::new(Mutex::new(None)),
        }
    }

    async fn send_market_order(&self) -> Result<(), Box<dyn std::error::Error>> {
        println!("🚀 Sending test order for token: {}...", &self.token_id[..8]);

        // 记录发送时间
        {
            let mut sent_time = self.order_sent_time.lock().unwrap();
            *sent_time = Some(Instant::now());
        }

        let client = Client::new();

        // 创建市价买单请求
        let order_request = MarketOrderRequest {
            token_id: self.token_id.clone(),
            amount: 1.0,
            side: "BUY".to_string(),
        };

        // 注意：这里需要实际的Polymarket API实现
        // 由于没有官方Rust库，这里提供一个框架
        let url = "https://clob.polymarket.com/orders";

        // 创建简化的订单数据（实际需要EIP-712签名）
        let order_data = json!({
            "token_id": order_request.token_id,
            "amount": order_request.amount.to_string(),
            "side": order_request.side,
            "type": "MARKET",
            "nonce": SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs(),
            "expiration": SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs() + 3600,
            "signature": "dummy_signature", // 实际需要EIP-712签名
        });

        let response = client
            .post(url)
            .header("Content-Type", "application/json")
            .json(&order_data)
            .send()
            .await?;

        let order_response: OrderResponse = response.json().await?;

        if order_response.success {
            if let Some(order_id) = order_response.order_id {
                let mut order_id_guard = self.order_id.lock().unwrap();
                *order_id_guard = Some(order_id.clone());
                println!("✅ Order sent successfully: {}", order_id);
            }
            println!("📊 Order response: {:?}", order_response);
        } else {
            println!("❌ Order failed: {:?}", order_response);
            let mut completed = self.test_completed.lock().unwrap();
            *completed = true;
        }

        Ok(())
    }

    async fn handle_websocket_message(&self, message: &str) -> Result<(), Box<dyn std::error::Error>> {
        if message == "PONG" {
            return Ok(());
        }

        let data: Value = serde_json::from_str(message)?;

        // 处理消息数组
        if let Some(messages) = data.as_array() {
            for msg in messages {
                self.process_single_message(msg).await?;
            }
        } else {
            self.process_single_message(&data).await?;
        }

        Ok(())
    }

    async fn process_single_message(&self, data: &Value) -> Result<(), Box<dyn std::error::Error>> {
        let event_type = data.get("event_type")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        let asset_id = data.get("asset_id")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        // 只处理我们关心的token
        if asset_id != self.token_id {
            return Ok(());
        }

        match event_type {
            "last_trade_price" => {
                self.handle_trade(data).await?;
            }
            "book" => {
                println!("📖 Book update received for {}...", &asset_id[..8]);
            }
            "price_change" => {
                println!("💹 Price change received for {}...", &asset_id[..8]);
            }
            _ => {}
        }

        Ok(())
    }

    async fn handle_trade(&self, data: &Value) -> Result<(), Box<dyn std::error::Error>> {
        let completed = *self.test_completed.lock().unwrap();
        if completed {
            return Ok(());
        }

        let price = data.get("price")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);

        let size = data.get("size")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);

        let side = data.get("side")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        println!("💹 Trade received: price={}, size={}, side={}", price, size, side);

        // 检查是否匹配我们的订单条件：price * size ≈ 1 且是买单
        if side == "BUY" && (price * size - 1.0).abs() < 0.01 {
            {
                let mut received_time = self.order_received_time.lock().unwrap();
                *received_time = Some(Instant::now());
            }

            {
                let mut completed = self.test_completed.lock().unwrap();
                *completed = true;
            }

            if let Some(sent_time) = *self.order_sent_time.lock().unwrap() {
                if let Some(received_time) = *self.order_received_time.lock().unwrap() {
                    let delay = received_time.duration_since(sent_time);
                    println!("🎯 TEST COMPLETED!");
                    println!("📊 Order sent time: {:?}", sent_time);
                    println!("📊 Order received time: {:?}", received_time);
                    println!("⏱️  Total delay: {:.3} seconds", delay.as_secs_f64());
                    println!("💰 Trade details: price={}, size={}, amount={}", price, size, price * size);
                }
            } else {
                println!("⚠️ Received trade but order_sent_time is None");
            }
        }

        Ok(())
    }

    async fn start_test(&self) -> Result<(), Box<dyn std::error::Error>> {
        println!("🚀 Starting delay test...");

        // 连接WebSocket
        let ws_url = format!("wss://ws-subscriptions-clob.polymarket.com/ws/market");
        let (ws_stream, _) = connect_async(&ws_url).await?;
        let (mut ws_sender, mut ws_receiver) = ws_stream.split();

        println!("✅ WebSocket connected");

        // 订阅指定token的市场数据
        let subscribe_msg = json!({
            "assets_ids": [self.token_id],
            "type": "market"
        });

        ws_sender.send(Message::Text(subscribe_msg.to_string())).await?;
        println!("📡 Subscribed to token: {}...", &self.token_id[..8]);

        // 等待WebSocket连接建立
        tokio::time::sleep(Duration::from_secs(2)).await;

        // 发送测试订单
        self.send_market_order().await?;

        // 等待测试完成或超时
        let timeout_duration = Duration::from_secs(30);
        let start_wait = Instant::now();

        loop {
            if *self.test_completed.lock().unwrap() {
                break;
            }

            if start_wait.elapsed() > timeout_duration {
                println!("⏰ Test timeout after {} seconds", timeout_duration.as_secs());
                break;
            }

            // 处理WebSocket消息
            if let Some(msg) = ws_receiver.next().await {
                match msg? {
                    Message::Text(text) => {
                        self.handle_websocket_message(&text).await?;
                    }
                    Message::Ping(data) => {
                        ws_sender.send(Message::Pong(data)).await?;
                    }
                    _ => {}
                }
            }

            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        if !*self.test_completed.lock().unwrap() {
            println!("❌ Test failed - no matching trade received");
        }

        Ok(())
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 从环境变量获取配置
    let token_id = env::var("TOKEN_ID")
        .unwrap_or_else(|_| "87764548274249185790544535749068827438576075246785627980243725233537059852677".to_string());

    let private_key = env::var("POLY_PRIVATE_KEY")
        .expect("POLY_PRIVATE_KEY environment variable is required");

    let proxy_address = env::var("PROXY_ADDRESS")
        .expect("PROXY_ADDRESS environment variable is required");

    println!("🎯 Testing delay for token: {}", token_id);

    // 创建并运行测试
    let tester = DelayTester::new(token_id, private_key, proxy_address);
    tester.start_test().await?;

    Ok(())
}
