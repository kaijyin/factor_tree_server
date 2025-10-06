# Rust 语法和库使用指南

本文档详细解释了 `test_delay_simple.rs` 中使用的 Rust 语法和库。

## 目录
1. [基础语法](#基础语法)
2. [异步编程](#异步编程)
3. [错误处理](#错误处理)
4. [序列化/反序列化](#序列化反序列化)
5. [WebSocket 通信](#websocket-通信)
6. [HTTP 客户端](#http-客户端)
7. [并发和同步](#并发和同步)
8. [时间处理](#时间处理)
9. [字符串处理](#字符串处理)
10. [环境变量](#环境变量)

---

## 基础语法

### 结构体定义

```rust
#[derive(Debug, Serialize, Deserialize)]
struct OrderResponse {
    success: bool,
    order_id: Option<String>,
    error_msg: Option<String>,
    // ...
}
```

**解释：**
- `#[derive(...)]` - 属性宏，自动生成代码
- `Debug` - 自动实现 `Debug` trait，用于打印调试信息
- `Serialize/Deserialize` - 自动实现序列化/反序列化
- `Option<T>` - 可选类型，表示值可能存在也可能不存在

**举例：**
```rust
let response = OrderResponse {
    success: true,
    order_id: Some("12345".to_string()),
    error_msg: None,
};
```

### 枚举类型

```rust
enum Message {
    Text(String),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
}
```

**解释：**
- `enum` - 定义枚举类型
- 每个变体可以包含不同类型的数据

### 泛型

```rust
struct DelayTester {
    order_sent_time: Arc<Mutex<Option<Instant>>>,
    // ...
}
```

**解释：**
- `Arc<Mutex<T>>` - 线程安全的引用计数智能指针
- `Option<T>` - 泛型可选类型

---

## 异步编程

### async/await 语法

```rust
async fn send_market_order(&self) -> Result<(), Box<dyn std::error::Error>> {
    // 异步函数体
    let response = client.post(url).send().await?;
    // ...
}
```

**解释：**
- `async fn` - 定义异步函数
- `await` - 等待异步操作完成
- `?` - 错误传播操作符

**举例：**
```rust
async fn fetch_data() -> Result<String, reqwest::Error> {
    let response = reqwest::get("https://api.example.com").await?;
    let text = response.text().await?;
    Ok(text)
}
```

### tokio 运行时

```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 主函数
}
```

**解释：**
- `#[tokio::main]` - 属性宏，将 main 函数转换为异步运行时入口
- 自动创建 tokio 运行时

---

## 错误处理

### Result 类型

```rust
fn parse_number(s: &str) -> Result<i32, std::num::ParseIntError> {
    s.parse::<i32>()
}
```

**解释：**
- `Result<T, E>` - 表示操作可能成功(Ok)或失败(Err)
- `?` 操作符自动处理错误传播

**举例：**
```rust
let number = "123".parse::<i32>()?; // 如果解析失败，错误会被传播
```

### Box<dyn std::error::Error>

```rust
async fn some_function() -> Result<(), Box<dyn std::error::Error>> {
    // 可以返回任何实现了 Error trait 的错误类型
}
```

**解释：**
- `Box<dyn Trait>` - 堆分配的 trait 对象
- 允许返回不同类型的错误

---

## 序列化/反序列化

### serde 库

```rust
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Serialize, Deserialize)]
struct User {
    name: String,
    age: u32,
}
```

**解释：**
- `Serialize` - 将结构体转换为 JSON
- `Deserialize` - 将 JSON 转换为结构体
- `json!` 宏 - 创建 JSON 值

**举例：**
```rust
let user = User { name: "Alice".to_string(), age: 30 };
let json = serde_json::to_string(&user)?; // 序列化
let user2: User = serde_json::from_str(&json)?; // 反序列化

// 使用 json! 宏
let data = json!({
    "name": "Bob",
    "age": 25
});
```

---

## WebSocket 通信

### tokio-tungstenite 库

```rust
use tokio_tungstenite::{connect_async, tungstenite::Message};
use futures_util::{SinkExt, StreamExt};

// 连接 WebSocket
let (ws_stream, _) = connect_async(&ws_url).await?;
let (mut ws_sender, mut ws_receiver) = ws_stream.split();

// 发送消息
ws_sender.send(Message::Text("Hello".to_string())).await?;

// 接收消息
while let Some(msg) = ws_receiver.next().await {
    match msg? {
        Message::Text(text) => println!("Received: {}", text),
        Message::Ping(data) => ws_sender.send(Message::Pong(data)).await?,
        _ => {}
    }
}
```

**解释：**
- `connect_async` - 异步连接 WebSocket
- `split()` - 分离发送和接收端
- `SinkExt/StreamExt` - 提供发送和接收方法
- `Message` - WebSocket 消息类型

---

## HTTP 客户端

### reqwest 库

```rust
use reqwest::Client;

let client = Client::new();
let response = client
    .post("https://api.example.com/endpoint")
    .header("Content-Type", "application/json")
    .json(&data)
    .send()
    .await?;

let result: MyStruct = response.json().await?;
```

**解释：**
- `Client` - HTTP 客户端
- 链式调用构建请求
- `json()` - 自动序列化请求体
- `send().await` - 异步发送请求

---

## 并发和同步

### Arc 和 Mutex

```rust
use std::sync::{Arc, Mutex};

let data = Arc::new(Mutex::new(0));
let data_clone = Arc::clone(&data);

// 在另一个线程中修改数据
tokio::spawn(async move {
    let mut value = data_clone.lock().unwrap();
    *value += 1;
});
```

**解释：**
- `Arc` - 原子引用计数，允许多个所有者
- `Mutex` - 互斥锁，确保线程安全访问
- `Arc::clone()` - 克隆引用计数，不克隆数据

### 线程安全访问

```rust
let order_sent_time = Arc::new(Mutex::new(None));

// 设置值
{
    let mut sent_time = order_sent_time.lock().unwrap();
    *sent_time = Some(Instant::now());
}

// 读取值
if let Some(time) = *order_sent_time.lock().unwrap() {
    println!("Order sent at: {:?}", time);
}
```

---

## 时间处理

### Instant 和 Duration

```rust
use std::time::{Duration, Instant};

let start = Instant::now();
// 执行一些操作
let elapsed = start.elapsed();
println!("操作耗时: {:?}", elapsed);

// 等待指定时间
tokio::time::sleep(Duration::from_secs(1)).await;
```

**解释：**
- `Instant` - 表示时间点，用于测量时间间隔
- `Duration` - 表示时间长度
- `elapsed()` - 计算从创建到现在的经过时间

---

## 字符串处理

### String 和 &str

```rust
let s1 = String::from("Hello"); // 拥有所有权的字符串
let s2 = "World"; // 字符串切片

// 字符串拼接
let combined = format!("{} {}", s1, s2);

// 字符串切片
let slice = &s1[0..5]; // "Hello"
```

**解释：**
- `String` - 拥有所有权的字符串类型
- `&str` - 字符串切片，借用字符串数据
- `format!` - 格式化字符串宏

### 字符串转换

```rust
let number = 42;
let number_str = number.to_string(); // 数字转字符串
let parsed: i32 = "123".parse().unwrap(); // 字符串转数字

// 字符串切片
let token_id = "87764548274249185790544535749068827438576075246785627980243725233537059852677";
let short_id = &token_id[..8]; // 前8个字符
```

---

## 环境变量

### std::env 模块

```rust
use std::env;

// 获取环境变量，如果不存在则使用默认值
let token_id = env::var("TOKEN_ID")
    .unwrap_or_else(|_| "default_token".to_string());

// 获取必需的环境变量
let private_key = env::var("POLY_PRIVATE_KEY")
    .expect("POLY_PRIVATE_KEY environment variable is required");
```

**解释：**
- `env::var()` - 获取环境变量
- `unwrap_or_else()` - 如果失败则执行闭包
- `expect()` - 如果失败则 panic 并显示消息

---

## 模式匹配

### match 表达式

```rust
match event_type {
    "last_trade_price" => {
        self.handle_trade(data).await?;
    }
    "book" => {
        println!("Book update received");
    }
    "price_change" => {
        println!("Price change received");
    }
    _ => {} // 默认情况
}
```

**解释：**
- `match` - 模式匹配表达式
- `_` - 通配符，匹配任何值
- 必须覆盖所有可能的情况

### if let 表达式

```rust
if let Some(order_id) = order_response.order_id {
    println!("Order ID: {}", order_id);
} else {
    println!("No order ID");
}
```

**解释：**
- `if let` - 简化模式匹配
- 只处理匹配的情况

---

## 闭包

### 闭包语法

```rust
let numbers = vec![1, 2, 3, 4, 5];
let doubled: Vec<i32> = numbers.iter()
    .map(|x| x * 2)  // 闭包
    .collect();

// 闭包捕获环境变量
let multiplier = 10;
let result: Vec<i32> = numbers.iter()
    .map(|x| x * multiplier)  // 捕获 multiplier
    .collect();
```

**解释：**
- `|x| x * 2` - 闭包语法
- 可以捕获外部变量
- 用于函数式编程操作

---

## 迭代器

### 迭代器方法

```rust
let numbers = vec![1, 2, 3, 4, 5];

// 过滤
let evens: Vec<i32> = numbers.iter()
    .filter(|&x| x % 2 == 0)
    .cloned()
    .collect();

// 映射
let squares: Vec<i32> = numbers.iter()
    .map(|x| x * x)
    .collect();

// 查找
let found = numbers.iter().find(|&x| x == 3);
```

**解释：**
- `iter()` - 创建迭代器
- `filter()` - 过滤元素
- `map()` - 转换元素
- `collect()` - 收集到集合中

---

## 错误处理最佳实践

### 组合错误处理

```rust
async fn process_data() -> Result<(), Box<dyn std::error::Error>> {
    let data = fetch_data().await?;  // 自动传播错误
    let processed = process(&data)?; // 自动传播错误
    save(processed).await?;          // 自动传播错误
    Ok(())
}
```

### 自定义错误类型

```rust
#[derive(Debug)]
enum MyError {
    NetworkError(reqwest::Error),
    ParseError(serde_json::Error),
    CustomError(String),
}

impl std::fmt::Display for MyError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            MyError::NetworkError(e) => write!(f, "Network error: {}", e),
            MyError::ParseError(e) => write!(f, "Parse error: {}", e),
            MyError::CustomError(msg) => write!(f, "Custom error: {}", msg),
        }
    }
}

impl std::error::Error for MyError {}
```

---

## 总结

这个 Rust 延迟测试脚本展示了现代 Rust 的主要特性：

1. **内存安全** - 通过所有权系统避免内存泄漏
2. **并发安全** - 通过 Arc/Mutex 实现线程安全
3. **异步编程** - 使用 async/await 处理 I/O 操作
4. **错误处理** - 使用 Result 类型进行优雅的错误处理
5. **模式匹配** - 使用 match 和 if let 进行条件处理
6. **函数式编程** - 使用迭代器和闭包进行数据处理

这些特性使得 Rust 在系统编程、网络编程和高性能应用中表现出色。
