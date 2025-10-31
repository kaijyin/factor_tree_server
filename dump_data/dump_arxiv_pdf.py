"""
arXiv q-fin.TR 文章批量下载器

功能：
- 从2025年开始下载所有q-fin.TR类别的论文
- 支持断点续传，避免重复下载
- 自动处理API限流
- 保存论文元数据到CSV文件

依赖库：
pip install arxiv requests
"""

import arxiv
import os
import time
import csv
from datetime import datetime
from typing import List, Dict
import logging
import re

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("arxiv_download.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


class ArxivDownloader:
    """arXiv论文下载器类"""

    def __init__(
        self,
        category: str = "q-fin.TR",
        start_date: int = 20250101,
        download_dir: str = "arxiv_papers",
    ):
        """
        初始化下载器

        参数:
            category: arXiv类别代码，默认为q-fin.TR（量化金融-交易与微观结构）
            start_date: 开始年份，默认2025
            download_dir: 论文下载目录
        """
        self.category = category
        self.start_date = start_date
        self.download_dir = download_dir
        self.metadata_file = os.path.join(download_dir, "papers_metadata.csv")

        # 创建下载目录
        os.makedirs(download_dir, exist_ok=True)

        # 已下载论文ID集合（用于断点续传）
        self.downloaded_ids = self._load_downloaded_ids()

    def _load_downloaded_ids(self) -> set:
        """
        从元数据文件加载已下载的论文ID

        返回:
            已下载论文ID的集合
        """
        downloaded = set()
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        downloaded.add(row["arxiv_id"])
                logger.info(f"已加载 {len(downloaded)} 条已下载记录")
            except Exception as e:
                logger.warning(f"加载元数据文件失败: {e}")
        return downloaded

    def search_papers(self, max_results: int = 2000) -> List[arxiv.Result]:
        """
        搜索符合条件的论文

        参数:
            max_results: 最大返回结果数

        返回:
            论文结果列表
        """
        # 构建搜索查询：特定类别且发布日期从指定年份开始
        query = f"cat:{self.category} AND submittedDate:[{self.start_date} TO 20991231]"

        logger.info(f"开始搜索论文，查询条件: {query}")

        # 创建搜索客户端
        big_slow_client = arxiv.Client(
            page_size=max_results, delay_seconds=3, num_retries=5
        )
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,  # 按提交日期排序
            sort_order=arxiv.SortOrder.Ascending,  # 升序排列
        )
        papers = []
        try:
            for result in big_slow_client.results(search):
                papers.append(result)
                if len(papers) % 100 == 0:
                    logger.info(f"已获取 {len(papers)} 篇论文元数据")
        except Exception as e:
            logger.error(f"搜索过程中出错: {e}")

        logger.info(f"搜索完成，共找到 {len(papers)} 篇论文")
        return papers

    def download_paper(self, paper: arxiv.Result) -> bool:
        """
        下载单篇论文

        参数:
            paper: arxiv论文结果对象

        返回:
            下载是否成功
        """
        arxiv_id = paper.entry_id.split("/")[-1]

        # 检查是否已下载
        if arxiv_id in self.downloaded_ids:
            logger.info(f"论文 {arxiv_id} 已存在，跳过下载")
            return True

        # 构建文件名（使用arxiv_id作为文件名，避免特殊字符问题）
        filename = f"{paper.title} ({arxiv_id}).pdf"
        filename = re.sub(r'[\ / : ? * " < > |]', " ", filename)
        filepath = os.path.join(self.download_dir, filename)

        try:
            logger.info(f"正在下载: {filename}")

            # 下载PDF文件
            paper.download_pdf(dirpath=self.download_dir, filename=filename)

            # 保存元数据
            self._save_metadata(paper, filepath)

            # 添加到已下载集合
            self.downloaded_ids.add(arxiv_id)

            logger.info(f"成功下载: {filename}")

            # API限流保护：每次下载后等待3秒
            time.sleep(3)

            return True

        except Exception as e:
            logger.error(f"下载失败 {arxiv_id}: {e}")
            return False

    def _save_metadata(self, paper: arxiv.Result, filepath: str):
        """
        保存论文元数据到CSV文件

        参数:
            paper: arxiv论文结果对象
            filepath: PDF文件路径
        """
        arxiv_id = paper.entry_id.split("/")[-1]

        # 准备元数据
        metadata = {
            "arxiv_id": arxiv_id,
            "title": paper.title,
            "authors": ", ".join([author.name for author in paper.authors]),
            "published": paper.published.strftime("%Y-%m-%d"),
            "updated": paper.updated.strftime("%Y-%m-%d") if paper.updated else "",
            "abstract": paper.summary.replace("\n", " "),
            "categories": ", ".join(paper.categories),
            "pdf_url": paper.pdf_url,
            "local_path": filepath,
            "download_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        # 判断是否需要写入表头
        file_exists = os.path.exists(self.metadata_file)

        try:
            with open(self.metadata_file, "a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=metadata.keys())

                # 如果文件不存在，先写入表头
                if not file_exists:
                    writer.writeheader()

                writer.writerow(metadata)
        except Exception as e:
            logger.error(f"保存元数据失败: {e}")

    def download_all(self):
        """
        下载所有符合条件的论文
        """
        logger.info(
            f"开始下载 {self.category} 类别从 {self.start_date} 年至今的所有论文"
        )

        # 搜索论文
        papers = self.search_papers()

        if not papers:
            logger.warning("未找到符合条件的论文")
            return

        # 统计信息
        total = len(papers)
        success = 0
        failed = 0
        skipped = len(
            [p for p in papers if p.entry_id.split("/")[-1] in self.downloaded_ids]
        )

        logger.info(f"需要下载的论文: {total - skipped} 篇（已跳过 {skipped} 篇）")

        # 批量下载
        for idx, paper in enumerate(papers, 1):
            arxiv_id = paper.entry_id.split("/")[-1]

            if arxiv_id in self.downloaded_ids:
                continue

            logger.info(f"进度: [{idx}/{total}]")

            if self.download_paper(paper):
                success += 1
            else:
                failed += 1

            # 每下载10篇论文打印一次统计
            if success % 10 == 0:
                logger.info(
                    f"当前统计 - 成功: {success}, 失败: {failed}, 跳过: {skipped}"
                )

        # 最终统计
        logger.info("=" * 50)
        logger.info(f"下载完成！")
        logger.info(f"总论文数: {total}")
        logger.info(f"成功下载: {success} 篇")
        logger.info(f"失败下载: {failed} 篇")
        logger.info(f"跳过下载: {skipped} 篇")
        logger.info(f"下载完成！")
        logger.info("=" * 50)


if __name__ == "__main__":
    downloader = ArxivDownloader(
        start_date=20250101, download_dir="output/arxiv_papers"
    )
    downloader.download_all()
