(function () {
  const alertBox = document.getElementById("auth-alert");
  let resetEmail = "";

  function showAlert(message, kind, target = alertBox) {
    if (!target) return;
    target.textContent = message;
    target.classList.remove(
      "hidden",
      "bg-red-500/10",
      "border-red-500/30",
      "text-red-300",
      "bg-emerald-500/10",
      "border-emerald-500/30",
      "text-emerald-300"
    );
    if (kind === "success") {
      target.classList.add("bg-emerald-500/10", "border-emerald-500/30", "text-emerald-300");
    } else {
      target.classList.add("bg-red-500/10", "border-red-500/30", "text-red-300");
    }
  }

  // Query param alerts on /login or /signup
  const params = new URLSearchParams(window.location.search);
  if (params.get("registered") === "1") {
    showAlert("Account created! Please sign in to open your assistant.", "success");
  } else if (params.get("error")) {
    showAlert(params.get("error"), "error");
  }

  const emailParam = params.get("email");
  const emailInput = document.getElementById("email");
  if (emailParam && emailInput) {
    emailInput.value = emailParam;
  }

  // Password eye toggles
  document.querySelectorAll("[data-toggle-pwd]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.togglePwd);
      if (!target) return;
      target.type = target.type === "password" ? "text" : "password";
    });
  });

  // Preferred mode pill selector on /signup
  const modeInput = document.getElementById("preferred_mode");
  document.querySelectorAll(".mode-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".mode-pill").forEach((p) => {
        p.className = "mode-pill px-4 py-1.5 rounded-full text-xs font-medium bg-[#242424] text-[#d4d4d4] hover:bg-[#303030] transition";
      });
      pill.className = "mode-pill px-4 py-1.5 rounded-full text-xs font-semibold bg-[#a5b4fc] text-[#111827] transition";
      if (modeInput) modeInput.value = pill.dataset.mode || "voice_chat";
    });
  });

  // Guest entry is handled directly via <a href="/api/auth/guest"> links

  // Sign up form
  const signupForm = document.getElementById("signup-form");
  if (signupForm) {
    signupForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = document.getElementById("signup-btn");
      const label = btn.querySelector("span");
      btn.disabled = true;
      if (label) label.textContent = "Creating account...";
      try {
        const res = await fetch("/api/auth/signup", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: document.getElementById("name").value,
            email: document.getElementById("email").value,
            password: document.getElementById("password").value,
            preferred_mode: modeInput ? modeInput.value : "voice_chat",
          }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          showAlert(data.error || "Sign up failed.", "error");
        } else {
          window.location.href = data.redirect || "/login?registered=1";
        }
      } catch (_) {
        showAlert("Network error. Please try again.", "error");
      } finally {
        btn.disabled = false;
        if (label) label.textContent = "Create account";
      }
    });
  }

  // Sign in form
  const loginForm = document.getElementById("login-form");
  if (loginForm) {
    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = document.getElementById("login-btn");
      const label = btn.querySelector("span");
      btn.disabled = true;
      if (label) label.textContent = "Signing in...";
      try {
        const res = await fetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            email: document.getElementById("email").value,
            password: document.getElementById("password").value,
          }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          showAlert(data.error || "Sign in failed.", "error");
        } else {
          window.location.href = data.redirect || "/chat";
        }
      } catch (_) {
        showAlert("Network error. Please try again.", "error");
      } finally {
        btn.disabled = false;
        if (label) label.textContent = "Sign in";
      }
    });
  }

  // Forgot password modal (6-digit OTP)
  const forgotModal = document.getElementById("forgot-modal");
  const forgotAlert = document.getElementById("forgot-alert");
  const forgotSubtitle = document.getElementById("forgot-subtitle");
  const step1Form = document.getElementById("forgot-step1-form");
  const step2Form = document.getElementById("forgot-step2-form");
  const openForgotBtn = document.getElementById("open-forgot-btn");
  const closeForgotBtn = document.getElementById("close-forgot-btn");

  if (openForgotBtn && forgotModal) {
    let resetEmail = "";
    openForgotBtn.addEventListener("click", () => {
      resetEmail = "";
      if (forgotAlert) forgotAlert.classList.add("hidden");
      step1Form.classList.remove("hidden");
      step2Form.classList.add("hidden");
      forgotSubtitle.textContent = "Enter your registered email to receive a 6-digit code.";
      const currentEmail = document.getElementById("email")?.value || "";
      const fEmail = document.getElementById("forgot-email");
      if (fEmail && currentEmail) fEmail.value = currentEmail;
      forgotModal.classList.remove("hidden");
    });

    closeForgotBtn.addEventListener("click", () => forgotModal.classList.add("hidden"));
    forgotModal.addEventListener("click", (e) => {
      if (e.target === forgotModal) forgotModal.classList.add("hidden");
    });

    step1Form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = document.getElementById("forgot-step1-btn");
      btn.disabled = true;
      btn.textContent = "Sending code...";
      resetEmail = document.getElementById("forgot-email").value.trim();
      try {
        const res = await fetch("/api/auth/forgot-password", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email: resetEmail }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          showAlert(data.error || "Could not send verification code.", "error", forgotAlert);
        } else {
          if (forgotAlert) forgotAlert.classList.add("hidden");
          step1Form.classList.add("hidden");
          step2Form.classList.remove("hidden");
          forgotSubtitle.textContent = data.message || "Enter the 6-digit code and your new password.";
        }
      } catch (_) {
        showAlert("Network error. Please try again.", "error", forgotAlert);
      } finally {
        btn.disabled = false;
        btn.textContent = "Continue";
      }
    });

    step2Form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = document.getElementById("forgot-step2-btn");
      btn.disabled = true;
      btn.textContent = "Updating...";
      try {
        const res = await fetch("/api/auth/reset-password", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            email: resetEmail,
            code: document.getElementById("reset-otp-code").value,
            new_password: document.getElementById("reset-new-password").value,
          }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          showAlert(data.error || "Could not update password.", "error", forgotAlert);
        } else {
          forgotModal.classList.add("hidden");
          if (emailInput && data.email) emailInput.value = data.email;
          showAlert("Password updated! Sign in with your new password.", "success");
        }
      } catch (_) {
        showAlert("Network error. Please try again.", "error", forgotAlert);
      } finally {
        btn.disabled = false;
        btn.textContent = "Update password";
      }
    });
  }
})();
