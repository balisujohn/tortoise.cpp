// C2PA signing for generated WAVs (Phase 3 integration).
//
// The TORT-marked WAV is passed through the vendored c2pa-c-ffi
// library (third_party/c2pa-rs, built from vendored source by CMake)
// and signed with a leaf certificate issued from a throwaway local
// root CA generated for that one file and discarded afterwards, so
// files from the same install cannot be linked by a shared root
// identity. Signing is self-reported: the root is self-signed, so
// validators report the credential as untrusted. The mark proves the
// audio is unedited (hash binding), not who created it.
//
// Signing is mandatory: every generated output carries both the TORT
// chunk and a C2PA manifest. Callers must not write a file when this
// returns false.

#pragma once

#include "provenance.h"

#include <string>
#include <vector>

// Probe for the system `openssl` command, which key generation
// depends on. Returns true if `openssl version` exits successfully;
// on failure returns false and sets `error`. Call this before any
// expensive work (model loading/generation) so a missing openssl
// fails fast instead of only at signing time. On Windows key
// generation is unsupported (see c2pa_sign.cpp), so callers should
// not gate on this there.
bool c2pa_openssl_available(std::string &error);

// Sign the WAV bytes in `input` (already TORT-marked) into `output`.
// Returns true on success; on failure returns false and sets `error`.
// Never modifies `input`. Does not write any file itself.
bool c2pa_sign_wav(const std::vector<unsigned char> &input,
                   const ProvenanceInfo &provenance,
                   std::vector<unsigned char> &output, std::string &error);
