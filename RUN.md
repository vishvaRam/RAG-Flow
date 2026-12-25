python -m app.main

With Session

```JSON
{
  "session_id": "jee_physics01",
  "user_id": "student_123",
  "assistant_id": "asfasfasf",
  "messages": [
    {
      "role": "user",
      "content": "The area enclosed between the curves y = x^2 and y = |x| is:\n\n(A) 2/3 sq units\n\n(B) 1/3 sq units\n\n(C) 1/6 sq units\n\n(D) 4/3 sq units"
    }
  ],
  "exam": "JEE",
  "stream": false
}
```

```JSON
{
  "session_id": "jee_physics01",
  "user_id": "student_123",
  "assistant_id": "asfasfasf",
  "messages": [
    {
      "role": "user",
      "content": "The area bounded by the parabola y^2 = 8x and the line y = 2x is:\n\n(A) 4/3 sq units\n\n(B) 8/3 sq units\n\n(C) 16/3 sq units\n\n(D) 2/3 sq units"
    }
  ],
  "exam": "JEE",
  "stream": false
}
```

```JSON
{
  "session_id": "jee_physics01",
  "user_id": "student_123",
  "assistant_id": "asfasfasf",
  "messages": [
    {
      "role": "user",
      "content": "What is the APPLICATION OF INTEGRALS"
    }
  ],
  "exam": "JEE",
  "stream": false
}
```

---

```JSON
{
  "session_id": "jee_physics01",
  "user_id": "student_123",
  "assistant_id": "asfasfasf",
  "messages": [
    {
      "role": "user",
      "content": "What is the value of $\\int_{-1}^{1} \\sin^5 x \\cos^4 x \\, dx$, and how can the properties of even and odd functions be used to evaluate it without computing the full antiderivative?"
    }
  ],
  "exam": "JEE",
  "stream": false
}
```

---

```JSON
{
  "session_id": "jee_physics01",
  "user_id": "student_123",
  "assistant_id": "asfasfasf",
  "messages": [
    {
      "role": "user",
      "content": "How do you evaluate the indefinite integral $\\int e^x \\left(\\tan^{-1} x + \\frac{1}{1+x^2}\\right) dx$ using the standard formula $\\int e^x [f(x) + f'(x)] \\, dx = e^x f(x) + C$?"
    }
  ],
  "exam": "JEE",
  "stream": false
}
```

---

```JSON
{
  "session_id": "jee_physics01",
  "user_id": "student_123",
  "assistant_id": "asfasfasf",
  "messages": [
    {
      "role": "user",
      "content": "what are the NEWTON's laws?"
    }
  ],
  "exam": "JEE",
  "stream": false
}
```

---

```JSON
{
  "session_id": "jee_physics01",
  "user_id": "student_123",
  "assistant_id": "asfasfasf",
  "messages": [
    {
      "role": "user",
      "content": "Two point charges, +Q+Q and -Q−Q, are placed a distance dd apart. What is the electric field magnitude at a point exactly midway between them?"
    }
  ],
  "exam": "JEE",
  "stream": false
}
```

---

```JSON
{
  "session_id": "jee_physics01",
  "user_id": "student_123",
  "assistant_id": "asfasfasf",
  "messages": [
    {
      "role": "user",
      "content": "State the key observation that demonstrates the particle nature of light in the photoelectric effect, and write the Einstein's photoelectric equation."
    }
  ],
  "exam": "JEE",
  "stream": false
}
```

---

```JSON
{
  "session_id": "jee_physics01",
  "user_id": "student_123",
  "assistant_id": "asfasfasf",
  "messages": [
    {
      "role": "user",
     "content": "A steel rod is fixed between two rigid supports at 20^{\\circ}\\text{C}20circtextC. The rod is then heated to 50^{\\circ}\\text{C}50circtextC. If the Young's modulus of steel is YY and its coefficient of linear expansion is \\alphaalpha, derive the expression for the thermal stress developed in the rod."
    }
  ],
  "exam": "JEE",
  "stream": false
}
```

---

# Search

```JSON
{
    "query": "Newtons laws of motion",
    "top_k": 5
}
```

---

# Chat

```JSON
{
  "messages": [
    {
      "role": "user",
      "content": "Explain Newton's laws of motion with examples"
    }
  ],
  "stream": false,
  "subject_filter": null,
  "topic_filter": null,
  "top_k": 5,
  "temperature": 0.7
}{
  "messages": [
    {
      "role": "user",
      "content": "Explain Newton's laws of motion with examples"
    }
  ],
  "stream": false,
  "subject_filter": null,
  "topic_filter": null,
  "top_k": 5,
  "temperature": 0.7
}{
  "messages": [
    {
      "role": "user",
      "content": "Explain chemical bonding and molecular orbital theory in detail"
    }
  ],
  "stream": true,
  "subject_filter": "Chemistry",
  "topic_filter": "ChemicalBonding",
  "top_k": 5,
  "temperature": 0.7
}
```

# Chat with images (POST /agent/chat)

Pass one or more image URLs via `image_urls` on a user turn (or at the top level for the latest user turn).
Aliases `img_urls`, `images`, `image_url`, `img_url` and OpenAI-style `content` blocks are also accepted.
URLs must be `http(s)` or base64 `data:image/...`; max 10 images per request. `LLM_MODEL` must be vision-capable.

```JSON
{
  "session_id": "jee_physics01",
  "user_id": "student_123",
  "messages": [
    {
      "role": "user",
      "content": "Solve the problem shown in these images",
      "image_urls": [
        "https://example.com/question.png",
        "https://example.com/diagram.jpg"
      ]
    }
  ],
  "exam": "JEE",
  "stream": false
}
```

