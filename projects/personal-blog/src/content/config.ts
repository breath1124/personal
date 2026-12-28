import { defineCollection, z } from "astro:content";

const blog = defineCollection({
  type: "content",
  schema: z.object({
    title: z.string(),
    description: z.string(),
    pubDate: z.date(),
    updatedDate: z.date().optional(),
    tags: z.array(z.string()).default([]),
    category: z.string().optional(),
    categories: z.array(z.string()).default([]),
    draft: z.boolean().default(false)
  })
});

const travel = defineCollection({
  type: "content",
  schema: z.object({
    title: z.string(),
    description: z.string(),
    destination: z.string(),
    region: z.string(),
    days: z.number().int().positive(),
    budget: z.string(),
    season: z.string(),
    transport: z.string().optional(),
    highlights: z.array(z.string()).default([]),
    pubDate: z.date(),
    updatedDate: z.date().optional(),
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(false)
  })
});

export const collections = { blog, travel };
