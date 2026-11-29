<?xml version="1.0" encoding="UTF-8"?>
<xsl:stylesheet version="1.0"
                xmlns:xsl="http://www.w3.org/1999/XSL/Transform"
                xmlns:frmwrk="Corel Framework Data"
                exclude-result-prefixes="frmwrk">
  <xsl:output method="xml" encoding="UTF-8" indent="yes" />
  <frmwrk:uiconfig>
    <frmwrk:applicationInfo userConfiguration="true" />
  </frmwrk:uiconfig>
  <xsl:template match="node()|@*">
    <xsl:copy><xsl:apply-templates select="node()|@*" /></xsl:copy>
  </xsl:template>

  <xsl:template match="uiConfig/items">
    <xsl:copy>
      <xsl:apply-templates select="node()|@*" />
      <!-- The SonGuo toolbar is one docked command bar holding the logo/settings
           button plus every feature button. CDR caps a single wpfhost item at
           ~330px, so the buttons are split across four hosts that sit side by
           side in the SAME bar (there is no separate floating "Lite" toolbar). -->
      <itemData guid="b58e9980-88e8-44b3-8b6b-6f6f6d2c4b71"
                type="wpfhost"
                hostedType="Addons\SonGuo-CDR\SonGuoCdr.dll,SonGuoCdr.SonGuoToolbar"
                enable="true" />
      <!-- CDR caps one wpfhost item at ~330px, so the buttons are split
           across four toolbar items that sit side by side. -->
      <itemData guid="b58e9981-88e8-44b3-8b6b-6f6f6d2c4b71"
                type="wpfhost"
                hostedType="Addons\SonGuo-CDR\SonGuoCdr.dll,SonGuoCdr.SonGuoToolbarPart2"
                enable="true" />
      <itemData guid="b58e9982-88e8-44b3-8b6b-6f6f6d2c4b71"
                type="wpfhost"
                hostedType="Addons\SonGuo-CDR\SonGuoCdr.dll,SonGuoCdr.SonGuoToolbarPart3"
                enable="true" />
      <itemData guid="b58e9983-88e8-44b3-8b6b-6f6f6d2c4b71"
                type="wpfhost"
                hostedType="Addons\SonGuo-CDR\SonGuoCdr.dll,SonGuoCdr.SonGuoToolbarPart4"
                enable="true" />
      <!-- Menu/check-button entry for the real Docker. -->
      <itemData guid="d0b3b9c1-5c7d-4d6c-9e11-1d3c839e4a71"
                type="checkButton"
                check="*Docker('d8df2c6d-6cd1-4d59-bb50-338373532ca2')"
                noBmpOnMenu="true"
                userCaption="松果"
                dynamicCategory="fda5ac3a-6cf6-46b4-89b0-80a6abdbb2f2"
                enable="true" />
      <itemData guid="c87a7f19-a1a2-4f02-8bf2-8bb44d0df88d"
                type="wpfhost"
                hostedType="Addons\SonGuo-CDR\SonGuoCdr.dll,SonGuoCdr.SonGuoDock"
                enable="true" />
    </xsl:copy>
  </xsl:template>

  <xsl:template match="uiConfig/commandBars">
    <xsl:copy>
      <xsl:apply-templates select="node()|@*" />
      <xsl:if test="not(commandBarData[@guid='9a5426d6-48f6-4d5d-bb2f-7e8f74bd1e3c'])">
      <commandBarData guid="9a5426d6-48f6-4d5d-bb2f-7e8f74bd1e3c"
                        nonLocalizableName="SonGuoCdrToolbarV2"
                        userCaption="SonGuo-CDR"
                        locked="false"
                        movable="true"
                        canFloat="true"
                        allowDock="true"
                        customizable="true"
                        visible="true"
                        type="toolbar"
                        dock="top">
          <toolbar dock="top" itemFace="textRightOfImage">
            <item guidRef="b58e9980-88e8-44b3-8b6b-6f6f6d2c4b71" dock="top" />
            <item guidRef="b58e9981-88e8-44b3-8b6b-6f6f6d2c4b71" dock="top" />
            <item guidRef="b58e9982-88e8-44b3-8b6b-6f6f6d2c4b71" dock="top" />
            <item guidRef="b58e9983-88e8-44b3-8b6b-6f6f6d2c4b71" dock="top" />
          </toolbar>
        </commandBarData>
      </xsl:if>
    </xsl:copy>
  </xsl:template>

  <xsl:template match="uiConfig/dockers">
    <xsl:copy>
      <xsl:apply-templates select="node()|@*" />
      <dockerData guid="d8df2c6d-6cd1-4d59-bb50-338373532ca2"
                  userCaption="SonGuo-CDR"
                  wantReturn="true"
                  focusStyle="noThrow">
        <container>
          <item dock="fill" margin="0,0,0,0" guidRef="c87a7f19-a1a2-4f02-8bf2-8bb44d0df88d" />
        </container>
      </dockerData>
    </xsl:copy>
  </xsl:template>

  <xsl:template match="uiConfig/containers/container[@guid='bee85f91-3ad9-dc8d-48b5-d2a87c8b2109']/container[@guid='Framework_MainFrame-layout']/dockHost[@guid='894bf987-2ec1-8f83-41d8-68f6797d0db4']/toolbar[@guidRef='c2b44f69-6dec-444e-a37e-5dbf7ff43dae']">
    <xsl:copy-of select="." />
    <xsl:if test="not(//toolbar[@guidRef='9a5426d6-48f6-4d5d-bb2f-7e8f74bd1e3c'])">
      <toolbar guidRef="9a5426d6-48f6-4d5d-bb2f-7e8f74bd1e3c" dock="top" />
    </xsl:if>
  </xsl:template>
</xsl:stylesheet>
