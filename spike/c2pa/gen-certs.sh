#!/bin/sh
# Spike only: throwaway local root CA issuing one leaf per EKU variant.
# Keys generated here are spike fixtures, never shipped in tortoise.
set -eu
cd "$(dirname "$0")"
ROOT=certs/root
mkdir -p certs out manifests

if [ ! -f "$ROOT.pem" ]; then
  openssl ecparam -name prime256v1 -genkey -noout -out "$ROOT.key"
  openssl req -x509 -new -key "$ROOT.key" -days 3650 -sha256 \
    -subj "/CN=tortoise local root/O=balisujohn spike/C=US" \
    -addext "basicConstraints=critical,CA:TRUE,pathlen:0" \
    -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -out "$ROOT.pem"
  chmod 600 "$ROOT.key"
fi

# name:EKU OID
for spec in "email:1.3.6.1.5.5.7.3.4" "c2pa:1.3.6.1.4.1.62558.2.1" "docsign:1.3.6.1.5.5.7.3.36"; do
  name=${spec%%:*}; eku=${spec#*:}
  d="certs/$name"; mkdir -p "$d"
  [ -f "$d/leaf.pem" ] && continue
  openssl ecparam -name prime256v1 -genkey -noout -out "$d/leaf.key"
  openssl req -new -key "$d/leaf.key" -out "$d/leaf.csr" \
    -subj "/CN=tortoise.cpp/O=balisujohn/C=US"
  cat > "$d/ext.cnf" <<EOF
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature
extendedKeyUsage=$eku
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid,issuer
EOF
  openssl x509 -req -in "$d/leaf.csr" -CA "$ROOT.pem" -CAkey "$ROOT.key" \
    -CAcreateserial -days 365 -sha256 -out "$d/leaf.pem" -extfile "$d/ext.cnf"
  chmod 600 "$d/leaf.key"
done
echo "certs generated under certs/"
