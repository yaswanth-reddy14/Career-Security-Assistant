import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
import auth


class DeploymentTests(unittest.TestCase):
    def test_admin_bootstrap_requires_explicit_settings(self):
        with patch.dict(os.environ, {"ADMIN_USERNAME": "", "ADMIN_PASSWORD": ""}):
            with patch.object(auth, "create_user") as create:
                auth.ensure_default_admin()
        create.assert_not_called()

    def test_legacy_passwords_and_new_scrypt_hashes_verify(self):
        salt = "local-test-salt"
        password = "local-test-password"
        legacy = f"{salt}${hashlib.sha256((salt + password).encode()).hexdigest()}"
        new_hash = auth._hash_password(password)
        self.assertTrue(new_hash.startswith("scrypt:"))
        self.assertTrue(auth._verify_password(password, new_hash))
        self.assertTrue(auth._verify_password(password, legacy))
        self.assertFalse(auth._verify_password("different", legacy))

    def test_landing_remains_available_without_models(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(app, "MODEL_DIR", Path(directory)):
            with patch.dict(os.environ, {"MONGODB_URI": ""}):
                client = app.app.test_client()
                self.assertEqual(client.get("/").status_code, 200)
                response = client.get("/health")
                self.assertEqual(response.status_code, 503)
                self.assertFalse(response.json["models"]["employee"])

    def test_configured_mongo_outage_does_not_select_csv(self):
        with patch.dict(os.environ, {"MONGODB_URI": "mongodb://localhost"}):
            with patch.object(auth, "_mongo_client", side_effect=OSError("unreachable")):
                self.assertEqual(auth.get_user_storage_mode()[0], "unavailable")
                self.assertEqual(app.app.test_client().post("/signin").status_code, 503)


if __name__ == "__main__":
    unittest.main()
