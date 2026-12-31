// C2PA signing via the vendored c2pa-c-ffi library.
// See c2pa_sign.h. The library is compiled from third_party/c2pa-rs
// (vendored source, MIT OR Apache-2.0) by CMake, unconditionally:
// every output must carry a C2PA manifest.

#include "c2pa_sign.h"

#include "c2pa.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

#if defined(_WIN32)
#include <direct.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

namespace {

std::string json_escape(const std::string &value) {
  std::string out;
  out.reserve(value.size() + 2);
  for (unsigned char c : value) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b";  break;
      case '\f': out += "\\f";  break;
      case '\n': out += "\\n";  break;
      case '\r': out += "\\r";  break;
      case '\t': out += "\\t";  break;
      default:
        if (c < 0x20) {
          char buf[7];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out;
}

bool read_text_file(const std::string &path, std::string &out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::ostringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  return !out.empty();
}

bool file_exists(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return in.good();
}

bool ensure_dir(const std::string &path) {
  if (path.empty()) return false;
  std::string current;
#if defined(_WIN32)
  const char sep = '\\';
  if (path.size() >= 2 && path[1] == ':') current = path.substr(0, 2);
  for (size_t i = (current.empty() ? 0 : 2); i < path.size(); ++i) {
    if (path[i] == sep || path[i] == '/') {
      if (!current.empty()) _mkdir(current.c_str());
      current = path.substr(0, i);
    } else {
      current += path[i];
    }
  }
  _mkdir(path.c_str());
#else
  const char sep = '/';
  for (size_t i = 1; i < path.size(); ++i) {
    if (path[i] == sep) {
      current = path.substr(0, i);
      if (!current.empty()) ::mkdir(current.c_str(), 0755);
    }
  }
  ::mkdir(path.c_str(), 0755);
#endif
  return file_exists(path) || true; // mkdir failures surface later
}

void set_private_mode(const std::string &path) {
#if !defined(_WIN32)
  ::chmod(path.c_str(), 0600);
#endif
}

std::string shell_quote(const std::string &value) {
  std::string out = "'";
  for (char c : value) {
    if (c == '\'') out += "'\\''";
    else out += c;
  }
  out += "'";
  return out;
}

bool run_command(const std::string &command, std::string &error) {
  int rc = std::system(command.c_str());
  if (rc != 0) {
    error = "command failed (exit " + std::to_string(rc) + "): " + command;
    return false;
  }
  return true;
}

std::string c2pa_key_dir() {
  const char *override_dir = std::getenv("TORTOISE_C2PA_HOME");
  if (override_dir && *override_dir) return std::string(override_dir);
#if defined(_WIN32)
  const char *profile = std::getenv("USERPROFILE");
  if (profile && *profile)
    return std::string(profile) + "\\AppData\\Roaming\\tortoise\\c2pa";
#else
  const char *home = std::getenv("HOME");
  if (home && *home)
    return std::string(home) + "/.config/tortoise/c2pa";
#endif
  return "";
}

bool ensure_root(const std::string &dir, std::string &error) {
  std::string root_pem = dir + "/root.pem";
  std::string root_key = dir + "/root.key";
  if (file_exists(root_pem) && file_exists(root_key)) return true;
#if defined(_WIN32)
  error = "no C2PA signing keys in " + dir +
          " and key generation is not supported on this platform; "
          "provide root.pem and root.key in TORTOISE_C2PA_HOME";
  return false;
#else
  if (!ensure_dir(dir)) {
    error = "could not create C2PA key directory " + dir;
    return false;
  }
  if (!run_command("openssl ecparam -name prime256v1 -genkey -noout -out " +
                       shell_quote(root_key),
                   error))
    return false;
  if (!run_command("openssl req -x509 -new -key " + shell_quote(root_key) +
                       " -days 3650 -sha256 "
                       "-subj \"/CN=tortoise local root/O=tortoise.cpp/C=US\" "
                       "-addext \"basicConstraints=critical,CA:TRUE,pathlen:0\" "
                       "-addext \"keyUsage=critical,keyCertSign,cRLSign\" "
                       "-out " + shell_quote(root_pem),
                   error))
    return false;
  set_private_mode(root_key);
  return true;
#endif
}

// Issue a fresh leaf certificate from the local root for this run.
// The leaf key is written to disk (0600) and discarded by the next
// run; only the root key persists. Returns the leaf paths.
bool issue_leaf(const std::string &dir, std::string &leaf_pem,
                std::string &leaf_key, std::string &error) {
  leaf_pem = dir + "/leaf.pem";
  leaf_key = dir + "/leaf.key";
#if defined(_WIN32)
  // Key generation via the openssl CLI is not supported on this
  // platform, but a pre-provisioned leaf is usable as-is.
  if (file_exists(leaf_pem) && file_exists(leaf_key)) return true;
  error = "C2PA key generation is not supported on this platform; "
          "provide leaf.pem and leaf.key in TORTOISE_C2PA_HOME";
  return false;
#else
  std::string root_pem = dir + "/root.pem";
  std::string root_key = dir + "/root.key";
  std::string csr = dir + "/leaf.csr";
  std::string ext = dir + "/leaf.ext.cnf";
  {
    std::ofstream out(ext);
    if (!out) {
      error = "could not write " + ext;
      return false;
    }
    out << "basicConstraints=critical,CA:FALSE\n"
        << "keyUsage=critical,digitalSignature\n"
        << "extendedKeyUsage=1.3.6.1.5.5.7.3.4\n" // id-kp-emailProtection
        << "subjectKeyIdentifier=hash\n"
        << "authorityKeyIdentifier=keyid,issuer\n";
  }
  if (!run_command("openssl ecparam -name prime256v1 -genkey -noout -out " +
                       shell_quote(leaf_key),
                   error))
    return false;
  if (!run_command("openssl req -new -key " + shell_quote(leaf_key) +
                       " -out " + shell_quote(csr) +
                       " -subj \"/CN=tortoise.cpp/O=tortoise.cpp/C=US\"",
                   error))
    return false;
  if (!run_command("openssl x509 -req -in " + shell_quote(csr) +
                       " -CA " + shell_quote(root_pem) +
                       " -CAkey " + shell_quote(root_key) +
                       " -CAcreateserial -days 365 -sha256 -out " +
                       shell_quote(leaf_pem) + " -extfile " +
                       shell_quote(ext),
                   error))
    return false;
  set_private_mode(leaf_key);
  std::remove(csr.c_str());
  std::remove(ext.c_str());
  std::remove((dir + "/root.srl").c_str());
  return true;
#endif
}

std::string c2pa_manifest_json(const ProvenanceInfo &info) {
  std::ostringstream out;
  out << "{\"claim_version\":2"
      << ",\"claim_generator\":\"tortoise.cpp " << json_escape(TORTOISE_VERSION)
      << "\""
      << ",\"claim_generator_info\":[{\"name\":\"tortoise.cpp\",\"version\":\""
      << json_escape(TORTOISE_VERSION) << "\"}]"
      << ",\"assertions\":["
      << "{\"label\":\"c2pa.actions.v2\",\"data\":{\"actions\":["
      << "{\"action\":\"c2pa.created\",\"softwareAgent\":\"tortoise.cpp "
      << json_escape(TORTOISE_VERSION)
      << "\",\"digitalSourceType\":"
         "\"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia\""
      << "}],\"allActionsIncluded\":true}},"
      << "{\"label\":\"tortoise.provenance\",\"data\":{"
      << "\"provider\":\"" << json_escape(info.provider) << "\""
      << ",\"provider_url\":\"" << json_escape(info.provider_url) << "\""
      << ",\"created_at\":\"" << json_escape(info.created_at) << "\""
      << ",\"id\":\"" << json_escape(info.id) << "\""
      << ",\"action\":\"" << json_escape(info.action) << "\""
      << ",\"assistive_technology\":"
      << (info.assistive_technology ? "true" : "false")
      << "}}]}";
  return out.str();
}

std::string ffi_error() {
  char *err = c2pa_error();
  if (!err) return "unknown C2PA error";
  std::string message(err);
  c2pa_free(err);
  return message;
}

// In-memory stream for the C FFI. The context pointer is the
// MemoryStream itself, cast to the opaque StreamContext type.
struct MemoryStream {
  const unsigned char *src = nullptr;
  size_t src_size = 0;
  size_t src_pos = 0;
  std::vector<unsigned char> *dst = nullptr;
  size_t dst_pos = 0;
};

intptr_t mem_read(StreamContext *ctx, uint8_t *data, intptr_t len) {
  MemoryStream *s = reinterpret_cast<MemoryStream *>(ctx);
  if (!s->src || len <= 0 || s->src_pos >= s->src_size) return -1;
  size_t n = (size_t)len;
  if (n > s->src_size - s->src_pos) n = s->src_size - s->src_pos;
  std::memcpy(data, s->src + s->src_pos, n);
  s->src_pos += n;
  return (intptr_t)n;
}

intptr_t mem_write(StreamContext *ctx, const uint8_t *data, intptr_t len) {
  MemoryStream *s = reinterpret_cast<MemoryStream *>(ctx);
  if (!s->dst || len < 0) return -1;
  if (s->dst_pos + (size_t)len > s->dst->size())
    s->dst->resize(s->dst_pos + (size_t)len);
  if (len > 0) std::memcpy(s->dst->data() + s->dst_pos, data, (size_t)len);
  s->dst_pos += (size_t)len;
  return len;
}

intptr_t mem_seek(StreamContext *ctx, intptr_t offset, C2paSeekMode mode) {
  MemoryStream *s = reinterpret_cast<MemoryStream *>(ctx);
  size_t size = s->dst ? s->dst->size() : s->src_size;
  size_t &pos = s->dst ? s->dst_pos : s->src_pos;
  int64_t target = -1;
  if (mode == C2paSeekMode::Start) {
    if (offset < 0) return -1;
    target = offset;
  } else if (mode == C2paSeekMode::Current) {
    target = (int64_t)pos + offset;
  } else if (mode == C2paSeekMode::End) {
    target = (int64_t)size + offset;
  } else {
    return -1;
  }
  if (target < 0 || (uint64_t)target > size) return -1;
  pos = (size_t)target;
  return (intptr_t)pos;
}

intptr_t mem_flush(StreamContext *ctx) {
  (void)ctx;
  return 0;
}

} // namespace

bool c2pa_sign_wav(const std::vector<unsigned char> &input,
                   const ProvenanceInfo &provenance,
                   std::vector<unsigned char> &output, std::string &error) {
  std::string dir = c2pa_key_dir();
  if (dir.empty()) {
    error = "no home directory found for C2PA keys; set TORTOISE_C2PA_HOME";
    return false;
  }
  if (!ensure_root(dir, error)) return false;
  std::string leaf_pem, leaf_key;
  if (!issue_leaf(dir, leaf_pem, leaf_key, error)) return false;

  std::string cert_pem, private_key;
  if (!read_text_file(leaf_pem, cert_pem) ||
      !read_text_file(leaf_key, private_key)) {
    error = "could not read generated C2PA signing key in " + dir;
    return false;
  }

  std::string manifest = c2pa_manifest_json(provenance);

  MemoryStream src_stream;
  src_stream.src = input.data();
  src_stream.src_size = input.size();
  std::vector<unsigned char> dest_buffer;
  MemoryStream dst_stream;
  dst_stream.dst = &dest_buffer;

  C2paStream *src = c2pa_create_stream(
      reinterpret_cast<StreamContext *>(&src_stream), mem_read, mem_seek,
      mem_write, mem_flush);
  C2paStream *dst = c2pa_create_stream(
      reinterpret_cast<StreamContext *>(&dst_stream), mem_read, mem_seek,
      mem_write, mem_flush);
  if (!src || !dst) {
    error = ffi_error();
    if (src) c2pa_release_stream(src);
    if (dst) c2pa_release_stream(dst);
    return false;
  }

  C2paContext *ctx = c2pa_context_new();
  C2paBuilder *builder =
      ctx ? c2pa_builder_from_context(ctx) : nullptr;
  if (builder) builder = c2pa_builder_with_definition(builder, manifest.c_str());
  if (!ctx || !builder) {
    error = ffi_error();
    c2pa_release_stream(src);
    c2pa_release_stream(dst);
    if (builder) c2pa_free(builder);
    if (ctx) c2pa_free(ctx);
    return false;
  }

  C2paSignerInfo info;
  info.alg = "es256";
  info.sign_cert = cert_pem.c_str();
  info.private_key = private_key.c_str();
  info.ta_url = nullptr;
  C2paSigner *signer = c2pa_signer_from_info(&info);
  if (!signer) {
    error = ffi_error();
    c2pa_release_stream(src);
    c2pa_release_stream(dst);
    c2pa_free(builder);
    c2pa_free(ctx);
    return false;
  }

  int64_t result = c2pa_builder_sign(builder, "audio/wav", src, dst, signer,
                                     nullptr);
  if (result < 0) {
    error = ffi_error();
    c2pa_release_stream(src);
    c2pa_release_stream(dst);
    c2pa_free(signer);
    c2pa_free(builder);
    c2pa_free(ctx);
    return false;
  }
  c2pa_release_stream(src);
  c2pa_release_stream(dst);
  c2pa_free(signer);
  c2pa_free(builder);
  c2pa_free(ctx);

  output = dest_buffer;
  return true;
}
