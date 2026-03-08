#!/bin/bash
# =============================================================================
# NTFS → ext4 迁移脚本
# 流程:
#   Step 1: 从 NTFS 拷贝数据到 /home/yin/data（root ext4 上的临时备份）
#   Step 2: 验证拷贝完整性
#   Step 3: 卸载 NTFS
#   Step 4: 格式化为 ext4
#   Step 5: 挂载到 /data
#   Step 6: 从 /home/yin/data 拷贝回新 ext4 盘
#   Step 7: 验证并写入 fstab
# =============================================================================
set -e  # 任意步骤失败即退出

NTFS_MOUNT="/media/yin/FA147373147331AD2"  # NTFS 原始挂载点
BACKUP="/home/yin/data"                    # root ext4 上的临时备份目录
DST="/data"                                # 新 ext4 盘最终挂载点
DEVICE="/dev/nvme0n1p3"                    # 目标分区设备

echo "========================================"
echo "  NTFS → ext4 迁移脚本"
echo "  NTFS 盘: $NTFS_MOUNT"
echo "  临时备份: $BACKUP"
echo "  新挂载点: $DST ($DEVICE)"
echo "========================================"
echo ""

# ---------- Step 1: NTFS → /home/yin/data ----------
echo "[1/7] 从 NTFS 拷贝数据到临时备份目录 $BACKUP ..."
if ! mountpoint -q "$NTFS_MOUNT"; then
    echo "     ❌ $NTFS_MOUNT 未挂载，请先挂载 NTFS 分区"
    exit 1
fi
mkdir -p "$BACKUP"

# 拷贝 crypto_data
echo "     拷贝 crypto_data ..."
rsync -av --progress --stats \
    "$NTFS_MOUNT/crypto_data/" "$BACKUP/crypto_data/"

# 拷贝 .cache（如果存在）
if [ -d "$NTFS_MOUNT/.cache" ] && [ "$(ls -A $NTFS_MOUNT/.cache 2>/dev/null)" ]; then
    echo "     拷贝 .cache ..."
    rsync -av --progress "$NTFS_MOUNT/.cache/" "$BACKUP/.cache/"
fi

echo "     ✅ 拷贝到临时备份目录完成"

# ---------- Step 2: 验证拷贝完整性 ----------
echo ""
echo "[2/7] 验证 NTFS → 临时备份 的文件数量..."
NTFS_COUNT=$(find "$NTFS_MOUNT/crypto_data" -type f | wc -l)
BACKUP_COUNT=$(find "$BACKUP/crypto_data" -type f | wc -l)
echo "     NTFS 文件数:    $NTFS_COUNT"
echo "     临时备份文件数: $BACKUP_COUNT"

if [ "$NTFS_COUNT" -ne "$BACKUP_COUNT" ]; then
    echo "     ❌ 文件数不一致！中止操作，请检查后重试"
    exit 1
fi
echo "     ✅ 文件数一致，备份完整"

# ---------- Step 3: 卸载 NTFS ----------
echo ""
echo "[3/7] 卸载 NTFS 分区..."
sudo umount "$NTFS_MOUNT"
echo "     ✅ 已卸载 $NTFS_MOUNT"

# ---------- Step 4: 格式化为 ext4 ----------
echo ""
echo "[4/7] ⚠️  即将格式化 $DEVICE 为 ext4，此操作不可逆！"
echo "     按 Ctrl+C 取消，5 秒后继续..."
sleep 5
sudo mkfs.ext4 -L data "$DEVICE"
echo "     ✅ 格式化完成"

# ---------- Step 5: 挂载新 ext4 ----------
echo ""
echo "[5/7] 挂载新 ext4 到 $DST ..."
sudo mkdir -p "$DST"
sudo mount "$DEVICE" "$DST"
sudo chown yin:yin "$DST"
echo "     ✅ 挂载完成: $(df -h $DST | tail -1)"

# ---------- Step 6: /home/yin/data → 新 ext4 ----------
echo ""
echo "[6/7] 从临时备份拷贝数据到新 ext4 盘 $DST ..."
rsync -av --progress --stats \
    "$BACKUP/crypto_data/" "$DST/crypto_data/"

if [ -d "$BACKUP/.cache" ] && [ "$(ls -A $BACKUP/.cache 2>/dev/null)" ]; then
    rsync -av --progress "$BACKUP/.cache/" "$DST/.cache/"
fi
mkdir -p "$DST/.cache"
echo "     ✅ 拷贝到新 ext4 盘完成"

# ---------- Step 7: 验证 + fstab ----------
echo ""
echo "[7/7] 验证最终文件数并写入 fstab..."
FINAL_COUNT=$(find "$DST/crypto_data" -type f | wc -l)
echo "     临时备份文件数: $BACKUP_COUNT"
echo "     新 ext4 文件数: $FINAL_COUNT"

if [ "$BACKUP_COUNT" -ne "$FINAL_COUNT" ]; then
    echo "     ❌ 文件数不一致！请手动检查 $DST"
    exit 1
fi
echo "     ✅ 文件数一致，迁移完整"

FSTAB_LINE="LABEL=data  /data  ext4  defaults,noatime  0  2"
if grep -q "LABEL=data" /etc/fstab; then
    echo "     fstab 已存在 LABEL=data 条目，跳过"
else
    echo "$FSTAB_LINE" | sudo tee -a /etc/fstab
    echo "     ✅ 已写入 fstab"
fi

echo ""
echo "========================================"
echo "  ✅ 迁移完成！"
echo "  新 ext4 磁盘已挂载到 $DST"
echo "  磁盘使用情况: $(df -h $DST | tail -1)"
echo ""
echo "  确认一切正常后，可删除 root 上的临时备份以释放空间:"
echo "  rm -rf $BACKUP/crypto_data $BACKUP/.cache"
echo "========================================"
