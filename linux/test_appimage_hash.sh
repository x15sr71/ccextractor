#!/bin/bash
# TEMP, test branch only: which file does --version hash in a real AppImage?
# usage: test_appimage_hash.sh NEW.AppImage RELEASED.AppImage
new=$(realpath -e "$1") && released=$(realpath -e "$2") || exit 2
W=$(mktemp -d); bad=0
h(){ sha256sum < "$1" | cut -d' ' -f1; }
run(){ # label expected command...
  l=$1 want=$2; shift 2; out=$("$@" 2>&1); g=$(sed -n 's/.*File SHA256: //p' <<<"$out" | tr -d ' \r')
  case "$g" in "") r="none";; "$A") r=.AppImage;; "$I") r=inner;; *) r="other $g";; esac
  s=ok; [ "$want" != - ] && [ "$want" != "$r" ] && { s=BAD; bad=1; }; printf '%-9s %-40s %-12s %s\n' "$w" "$l" "$r" "$s"; }
for w in released new; do
  src=${!w}
  d=$W/$w; mkdir -p $d/bin $d/decoy "$d/with space" "$d/"$'caf\xe9' $d/ex; cp "$src" $d/x.AppImage || exit 2; chmod +x $d/x.AppImage; cd $d
  ln -s ../x.AppImage bin/ccextractor; cp x.AppImage "with space/x.AppImage"; cp x.AppImage $'caf\xe9/x.AppImage'; echo decoy > decoy/ccextractor
  (cd ex && ../x.AppImage --appimage-extract >/dev/null); root=$d/ex/squashfs-root
  real=$root/usr/bin/ccextractor; [ -f $real.bin ] && real=$real.bin
  A=$(h x.AppImage); I=$(h $real); [ ${#A} = 64 ] && [ ${#I} = 64 ] && [ $A != $I ] || exit 2; L=-; N=-; [ $w = new ] && { L=.AppImage; N=inner; }
  echo "$w AppImage=$A inner=$I AppRun -> $(readlink $root/AppRun || echo file)"
  run "./x.AppImage" $L ./x.AppImage --version
  run "absolute path" $L $d/x.AppImage --version
  run "from PATH" $L env PATH=$d/bin:$PATH ccextractor --version
  run "from PATH, decoy in cwd" $L bash -c "cd $d/decoy; PATH=$d/bin:\$PATH ccextractor --version"
  run "folder with a space" $L "./with space/x.AppImage" --version
  run "caf\\xe9 folder" $L $'./caf\xe9/x.AppImage' --version
  run "--appimage-extract-and-run" $L ./x.AppImage --appimage-extract-and-run --version
  run "extracted, AppRun by hand" $N $root/AppRun --version
  cp $real $d/plain; export LD_LIBRARY_PATH=$root/usr/lib
  run "plain binary" $N $d/plain --version
  run "plain, variables of this AppImage" $N env APPIMAGE=$d/x.AppImage APPDIR=$root $d/plain --version
  unset LD_LIBRARY_PATH
done
./x.AppImage --version | sed -n '1,12p'
exit $bad
