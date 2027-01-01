#!/usr/bin/env python3
"""Generate a C2PA manifest definition for one EKU variant.

Mirrors the fields provenance_make() produces in tortoise.cpp, so the
spike signs exactly what the real integration would claim.
"""
import json
import sys
from pathlib import Path

name = sys.argv[1]  # email | c2pa | docsign
manifest = {
    "claim_version": 2,
    "alg": "es256",
    "private_key": f"../certs/{name}/leaf.key",
    "sign_cert": f"../certs/{name}/leaf.pem",
    "claim_generator": "tortoise.cpp 0.1.0+81110c2",
    "claim_generator_info": [
        {"name": "tortoise.cpp", "version": "0.1.0+81110c2"}
    ],
    "assertions": [
        {
            "label": "c2pa.actions.v2",
            "data": {
                "actions": [
                    {
                        "action": "c2pa.created",
                        "softwareAgent": "tortoise.cpp 0.1.0+81110c2",
                        "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
                    }
                ],
                "allActionsIncluded": True,
            },
        }
    ],
}
out = Path(__file__).parent / "manifests" / f"{name}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(manifest, indent=2) + "\n")
print(out)
