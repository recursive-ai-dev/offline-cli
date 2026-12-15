#!/usr/bin/env bash
# update-paths.sh — sync clichat to every copy of it on the USB stick.
#
# The source of truth is the directory this script lives in (normally
# ~/clitool). It updates, when present:
#
#   <usb-root>/home/woez/clitool   git-clone copy (its .venv/.git are kept)
#   <usb-root>/opt/clichat         install copy behind
#                                  /usr/local/bin/clichat (its venv/ is kept)
#
# <usb-root> is the mounted USB system partition, whether the stick is
# plugged into this host (auto-detected, or --mount) or this machine was
# booted from the stick (then <usb-root> is /).
#
# Only src/ plus the top-level project files are synced; venvs are never
# touched (editable installs point at src/, so a sync takes effect at
# once, and this works fully offline). Each target's src/ is tar-backed
# up to <target>/.update-backups/ first (last 5 kept).
#
# Usage:
#   ./update-paths.sh                 update all paths (default)
#   ./update-paths.sh --check         report only; exit 1 if a copy is stale
#   ./update-paths.sh --dry-run       show what would be copied, change nothing
#   ./update-paths.sh --usb-root DIR  use DIR as the USB system root
#   ./update-paths.sh --mount         mount the stick (lubuntu_* label) if needed
#   ./update-paths.sh --device DEV    stick partition for --mount (default: auto)
#   ./update-paths.sh --no-backup     skip the pre-sync src/ tarball
set -uo pipefail

MODE="apply"            # apply | check
DRY_RUN=0
DO_MOUNT=0
NO_BACKUP=0
USB_ROOT=""
DEVICE=""
MOUNT_POINT="${CLICHAT_USB_MOUNT:-/tmp/opencode/clichat-usb}"
MOUNTED_BY_US=0
KEEP_BACKUPS=5
FAILED=0

say()  { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 2; }

usage() {
    # Print the leading comment block only (stop at first non-comment line),
    # so code lines never leak into --help output if the header grows.
    awk 'NR<3{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "${BASH_SOURCE[0]}"
}

# Top-level project files synced alongside src/ (single list for check+apply).
TOP_LEVEL_FILES=(pyproject.toml MANIFEST.in README.md LICENSE install.sh update-paths.sh)

while [ $# -gt 0 ]; do
    case "$1" in
        --apply) MODE="apply" ;;
        --check) MODE="check" ;;
        --dry-run|-n) DRY_RUN=1 ;;
        --mount) DO_MOUNT=1 ;;
        --no-backup) NO_BACKUP=1 ;;
        --usb-root) [ $# -ge 2 ] || die "--usb-root needs a path"; USB_ROOT="$2"; shift ;;
        --usb-root=*) USB_ROOT="${1#--usb-root=}" ;;
        --device) [ $# -ge 2 ] || die "--device needs a path"; DEVICE="$2"; shift ;;
        --device=*) DEVICE="${1#--device=}" ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1 (try --help)" ;;
    esac
    shift
done
[ "$MODE" = "check" ] && DRY_RUN=1

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -d "$SOURCE_DIR/src/clichat" ] \
    || die "no src/clichat next to this script ($SOURCE_DIR) — run it from the repo root"
SUDO=""
command -v sudo >/dev/null 2>&1 && SUDO="sudo"

for c in rsync tar diff find; do
    command -v "$c" >/dev/null 2>&1 || die "'$c' not found — cannot sync safely without it"
done

cleanup_mount() {
    if [ "$MOUNTED_BY_US" = 1 ]; then
        sync 2>/dev/null || true
        $SUDO umount "$MOUNT_POINT" 2>/dev/null || umount "$MOUNT_POINT" 2>/dev/null || true
    fi
}
trap cleanup_mount EXIT

# --- locate the USB system root -------------------------------------------
is_usb_root() {
    # Require both copies so e.g. this host's / (which has ~/clitool but
    # no /opt/clichat) is never mistaken for the stick.
    [ -d "$1/opt/clichat/src/clichat" ] && [ -d "$1/home/woez/clitool/src/clichat" ]
}

detect_usb_root() {
    local cand
    # Any mounted filesystem that looks like the stick's system partition.
    while IFS= read -r cand; do
        [ -n "$cand" ] && is_usb_root "$cand" && { printf '%s\n' "$cand"; return 0; }
    done < <(findmnt -rn -o TARGET 2>/dev/null | sort -u)
    # Booted from the stick: the root filesystem is the USB root.
    if [ -d /opt/clichat/src/clichat ]; then printf '/\n'; return 0; fi
    return 1
}

mount_usb() {
    # Sets MOUNTED_BY_US and USB_ROOT in the main shell (no $() subshell:
    # state set there would be lost, including the EXIT-trap umount).
    if [ -z "$DEVICE" ]; then
        local dev label tran rm
        while read -r dev label tran rm; do
            case "$label" in
                lubuntu_*) : ;;
                *) continue ;;
            esac
            # When lsblk reports a transport, require USB: a cloned label on
            # an internal disk (tran=sata/nvme) must never be auto-mounted
            # and then --delete-synced. Empty TRAN = unknown, keep old logic.
            if [ -n "$tran" ] && [ "$tran" != "usb" ]; then
                continue
            fi
            # The host disk may carry the same lubuntu_* label (the stick
            # was cloned from it). Never touch a mounted partition — in
            # particular not the host's root filesystem.
            if [ -n "$(findmnt -n -o TARGET -S "$dev" 2>/dev/null)" ]; then
                continue
            fi
            DEVICE="$dev"
            break
        done < <(lsblk -rpn -o NAME,LABEL,TRAN,RM 2>/dev/null)
    fi
    [ -n "$DEVICE" ] && [ -b "$DEVICE" ] \
        || die "no unmounted lubuntu_* USB partition found (plug the stick in, or pass --device)"
    if [ -n "$(findmnt -n -o TARGET -S "$DEVICE" 2>/dev/null)" ]; then
        die "$DEVICE is already mounted — refusing to remount it (pass --usb-root for an existing mountpoint)"
    fi
    mkdir -p "$MOUNT_POINT" 2>/dev/null || $SUDO mkdir -p "$MOUNT_POINT"
    $SUDO mount -o rw,relatime "$DEVICE" "$MOUNT_POINT" \
        || mount -o rw,relatime "$DEVICE" "$MOUNT_POINT" \
        || die "could not mount $DEVICE on $MOUNT_POINT"
    MOUNTED_BY_US=1
    # Verify we really mounted the stick where we think we did.
    local mounted_dev
    mounted_dev="$(findmnt -n -o SOURCE --target "$MOUNT_POINT" 2>/dev/null)"
    [ "$mounted_dev" = "$DEVICE" ] \
        || die "mount verification failed: $MOUNT_POINT is $mounted_dev, expected $DEVICE"
    # Re-verify the mounted filesystem really is the stick before any
    # --delete rsync runs against it (the EXIT trap unmounts on die).
    is_usb_root "$MOUNT_POINT" \
        || die "$DEVICE mounted at $MOUNT_POINT does not look like the clichat USB stick (missing opt/clichat or home/woez/clitool) — refusing to sync"
    USB_ROOT="$MOUNT_POINT"
}

if [ -n "$USB_ROOT" ]; then
    [ -d "$USB_ROOT" ] || die "--usb-root $USB_ROOT does not exist"
elif ! USB_ROOT="$(detect_usb_root)"; then
    USB_ROOT=""
    if [ "$DO_MOUNT" = 1 ]; then
        mount_usb
    fi
fi

# --- target list ------------------------------------------------------------
TARGETS=()
TARGET_KINDS=()   # clone | install

add_target() {
    local kind="$1" path="$2"
    [ -d "$path" ] || return 0
    # Skip the source copy itself (compare physical paths).
    if [ "$(cd "$path" && pwd -P)" = "$(cd "$SOURCE_DIR" && pwd -P)" ]; then
        return 0
    fi
    local existing
    for existing in "${TARGETS[@]:-}"; do
        [ "$existing" = "$path" ] && return 0
    done
    TARGETS+=("$path")
    TARGET_KINDS+=("$kind")
}

if [ -n "$USB_ROOT" ]; then
    add_target clone   "$USB_ROOT/home/woez/clitool"
    add_target install "$USB_ROOT/opt/clichat"
else
    warn "USB stick not found (not mounted) — nothing to update beyond this copy."
    warn "Plug it in and mount it, or re-run with --mount."
fi

# --- helpers ------------------------------------------------------------------
run_rsync() {
    # run_rsync <rsync-args...> -- <src/> <dst/>
    rsync "$@" || { [ -n "$SUDO" ] && $SUDO rsync "$@"; }
}

backup_target() {
    local target="$1" bdir="$2" stamp="$3" outfile
    bdir="$target/.update-backups"
    outfile="$bdir/src-$stamp.tar.gz"
    mkdir -p "$bdir" 2>/dev/null || $SUDO mkdir -p "$bdir" || return 1
    tar --exclude='__pycache__' --exclude='*.pyc' -czf "$outfile" \
            -C "$target" src 2>/dev/null \
        || $SUDO tar --exclude='__pycache__' --exclude='*.pyc' -czf "$outfile" \
            -C "$target" src || return 1
    # If sudo had to create the backup, hand it to the source owner so the
    # normal user can read/prune it later without sudo.
    local src_uid
    src_uid="$(stat -c %u "$SOURCE_DIR" 2>/dev/null || echo "")"
    if [ -n "$src_uid" ] && [ "$(stat -c %u "$outfile")" != "$src_uid" ]; then
        $SUDO chown "$src_uid:$(stat -c %g "$SOURCE_DIR")" "$bdir" "$outfile" 2>/dev/null || true
    fi
    # Keep only the newest $KEEP_BACKUPS.
    local old _old_file
    old="$(ls -t "$bdir"/src-*.tar.gz 2>/dev/null | tail -n +$((KEEP_BACKUPS + 1)) || true)"
    if [ -n "$old" ]; then
        while IFS= read -r _old_file; do
            [ -n "$_old_file" ] || continue
            rm -f "$_old_file" 2>/dev/null \
                || { [ -n "$SUDO" ] && $SUDO rm -f "$_old_file" 2>/dev/null; } \
                || true
        done <<< "$old"
    fi
    say "  backup: $outfile"
}

prune_pycache() {
    local target="$1"
    find "$target/src" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null \
        || $SUDO find "$target/src" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null \
        || true
}

src_differs() {
    ! diff -rq --exclude=__pycache__ --exclude='*.pyc' \
        "$SOURCE_DIR/src/clichat" "$1/src/clichat" >/dev/null 2>&1
}

check_target() {
    local kind="$1" target="$2" rc=0
    say "[$kind] $target"
    if src_differs "$target"; then
        say "  OUTDATED (src/ differs from $SOURCE_DIR):"
        diff -rq --exclude=__pycache__ --exclude='*.pyc' \
            "$SOURCE_DIR/src/clichat" "$target/src/clichat" 2>/dev/null \
            | sed 's/^/    /' | head -n 20
        rc=1
    else
        say "  CURRENT (src/)"
    fi
    local _tf
    for _tf in "${TOP_LEVEL_FILES[@]}"; do
        if ! cmp -s "$SOURCE_DIR/$_tf" "$target/$_tf" 2>/dev/null; then
            if [ "$_tf" = "pyproject.toml" ]; then
                say "  pyproject.toml differs (check dependencies before syncing)"
            else
                say "  $_tf differs"
            fi
            rc=1
        fi
    done
    if [ "$kind" = install ] && [ -n "$USB_ROOT" ]; then
        local link="$USB_ROOT/usr/local/bin/clichat"
        if [ -L "$link" ]; then
            say "  /usr/local/bin/clichat -> $(readlink "$link")"
        elif [ -e "$link" ]; then
            say "  /usr/local/bin/clichat exists (not a symlink)"
        else
            say "  no /usr/local/bin/clichat on the stick"
        fi
    fi
    return $rc
}

apply_target() {
    local kind="$1" target="$2" stamp="$3"
    say "[$kind] $target"
    # "Current" must also cover the top-level files themselves, otherwise
    # a target whose src/ is already synced never receives them (e.g. the
    # home clone on its first run after update-paths.sh was introduced).
    local files_current=1 _f
    for _f in "${TOP_LEVEL_FILES[@]}"; do
        if [ -f "$SOURCE_DIR/$_f" ]; then
            cmp -s "$SOURCE_DIR/$_f" "$target/$_f" 2>/dev/null || files_current=0
        fi
    done
    if ! src_differs "$target" && [ "$files_current" = 1 ]; then
        say "  CURRENT — nothing to do"
        return 0
    fi
    if [ "$NO_BACKUP" != 1 ] && [ "$DRY_RUN" != 1 ]; then
        backup_target "$target" "" "$stamp" || { warn "backup failed for $target"; return 1; }
    fi
    local dry=()
    [ "$DRY_RUN" = 1 ] && dry=(-n)
    if [ "$kind" = clone ]; then
        # Whole tree (keeps .git/.venv via excludes), then src/ mirrored.
        run_rsync -a "${dry[@]}" \
            --exclude=.git/ --exclude=.venv/ --exclude=venv/ \
            --exclude=__pycache__/ --exclude=.pytest_cache/ --exclude=.ruff_cache/ \
            -- "$SOURCE_DIR/" "$target/" || return 1
        run_rsync -a "${dry[@]}" --delete --exclude=__pycache__/ \
            -- "$SOURCE_DIR/src/" "$target/src/" || return 1
    else
        run_rsync -a "${dry[@]}" --delete --exclude=__pycache__/ \
            -- "$SOURCE_DIR/src/" "$target/src/" || return 1
        local f
        for f in "${TOP_LEVEL_FILES[@]}"; do
            [ -f "$SOURCE_DIR/$f" ] || continue
            run_rsync -a "${dry[@]}" -- "$SOURCE_DIR/$f" "$target/$f" || return 1
        done
    fi
    if [ "$DRY_RUN" = 1 ]; then
        say "  (dry run — nothing written)"
        return 0
    fi
    prune_pycache "$target"
    if src_differs "$target"; then
        warn "src/ still differs after sync: $target"
        return 1
    fi
    say "  UPDATED (src/ now matches $SOURCE_DIR)"
    # Best-effort smoke check through the target's own venv.
    local exe=""
    [ -x "$target/venv/bin/clichat" ]  && exe="$target/venv/bin/clichat"
    [ -x "$target/.venv/bin/clichat" ] && exe="$target/.venv/bin/clichat"
    if [ -n "$exe" ]; then
        local ver
        ver="$(timeout 20 "$exe" --version 2>/dev/null | head -n 1 || true)"
        if [ -n "$ver" ]; then
            say "  verify: $exe --version -> $ver"
        else
            warn "verify failed: $exe --version (expected if the stick is mounted noexec, or its venv python differs)"
        fi
    fi
    return 0
}

# --- run ----------------------------------------------------------------------
say "source: $SOURCE_DIR"
say "mode:   $MODE$([ "$DRY_RUN" = 1 ] && [ "$MODE" = "apply" ] && echo ' (dry run)')"
[ -n "$USB_ROOT" ] && say "usb:    $USB_ROOT"

if [ "${#TARGETS[@]}" = 0 ]; then
    say "no update targets found — nothing to do."
    exit 0
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
for i in "${!TARGETS[@]}"; do
    if [ "$MODE" = "check" ]; then
        check_target "${TARGET_KINDS[$i]}" "${TARGETS[$i]}" || FAILED=1
    else
        apply_target "${TARGET_KINDS[$i]}" "${TARGETS[$i]}" "$STAMP" || FAILED=1
    fi
done

if [ "$FAILED" = 1 ]; then
    say "done — WITH FAILURES above."
    exit 1
fi
say "done — all paths updated."
