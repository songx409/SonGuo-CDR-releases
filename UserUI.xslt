<?xml version="1.0" encoding="UTF-8"?>
<xsl:stylesheet version="1.0"
                xmlns:xsl="http://www.w3.org/1999/XSL/Transform"
                xmlns:frmwrk="Corel Framework Data"
                exclude-result-prefixes="frmwrk">
  <xsl:output method="xml" encoding="UTF-8" indent="yes" />
  <frmwrk:uiconfig>
    <frmwrk:compositeNode xPath="/uiConfig/commandBars/commandBarData[@guid='9a5426d6-48f6-4d5d-bb2f-7e8f74bd1e3c']" />
    <!-- CorelDRAW's Dockers/Window menu. This gives users a visible fallback
         when a custom toolbar has been compressed by the current workspace. -->
    <frmwrk:compositeNode xPath="/uiConfig/commandBars/commandBarData[@guid='3eaa9bbe-28fd-4672-9128-02974ee96332']" />
    <frmwrk:compositeNode xPath="/uiConfig/frame" />
  </frmwrk:uiconfig>
  <xsl:template match="node()|@*">
    <xsl:copy><xsl:apply-templates select="node()|@*" /></xsl:copy>
  </xsl:template>

  <!-- Add SonGuo-CDR to CorelDRAW's existing dockers menu. -->
  <xsl:template match="commandBarData[@guid='3eaa9bbe-28fd-4672-9128-02974ee96332']/menu">
    <xsl:copy>
      <xsl:apply-templates select="node()|@*" />
      <xsl:if test="not(./item[@guidRef='d0b3b9c1-5c7d-4d6c-9e11-1d3c839e4a71'])">
        <item guidRef="d0b3b9c1-5c7d-4d6c-9e11-1d3c839e4a71" />
      </xsl:if>
    </xsl:copy>
  </xsl:template>
</xsl:stylesheet>
